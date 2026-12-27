// Package share keeps what OpenPatches users publish, projects and single
// patches, in one SQLite file, and the accounts they publish with.
//
// An account is a code of six random words: no address, and a name only if the
// user has chosen one for others to see. Only a hash of the code is stored, so
// a lost code is lost.
package share

import (
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"database/sql"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "github.com/mattn/go-sqlite3"
)

const (
	KindProject   = "project"
	KindPatch     = "patch"
	KindContainer = "container" // several patches

	codeWords       = 6
	maxPerAccount   = 200
	maxAccountBytes = 20 << 20
	maxTotalBytes   = 1 << 30 // all documents together
	sessionIdle     = 365 * 24 * time.Hour
)

var (
	ErrNotFound = errors.New("not found")
	ErrFull     = errors.New("full")
	ErrCode     = errors.New("no account with that code")
	ErrDeclare  = errors.New("not declared")
	ErrTaken    = errors.New("name taken")
)

// The BIP-39 English word list: 2048 common words, no two of which start
// with the same four letters.
//
//go:embed words.txt
var wordList string

var words = strings.Fields(wordList)
var isWord = func() map[string]bool {
	m := make(map[string]bool, len(words))
	for _, w := range words {
		m[w] = true
	}
	return m
}()

// Item is something published, or saved for its owner only, without its
// document.
type Item struct {
	ID      string          `json:"id"`
	Kind    string          `json:"kind"`
	Name    string          `json:"name"`
	Author  string          `json:"author,omitempty"`
	Tags    []string        `json:"tags"`
	Summary json.RawMessage `json:"summary,omitempty"`
	Size    int             `json:"size"`
	Created int64           `json:"created"` // Unix milliseconds
	Updated int64           `json:"updated"`
	Mine    bool            `json:"mine,omitempty"`
	Private bool            `json:"private,omitempty"` // nobody but the owner learns that it exists
	Removed string          `json:"removed,omitempty"` // why it was taken down; the owner still sees it
}

// Query selects items. Every word of Text has to occur in the name, the
// author or a tag; every tag of Tags has to be there.
type Query struct {
	Text    string
	Tags    []string
	Kind    string
	Account int64 // who asks (0 = nobody), for Item.Mine and what is private
	Mine    bool  // only what Account published
	Limit   int
	Offset  int
}

type TagCount struct {
	Tag   string `json:"tag"`
	Count int    `json:"count"`
}

type Store struct {
	db       *sql.DB
	now      func() time.Time
	reserved string // see Reserve
}

// The tables of version 1; migrate brings them up to date.
const schema = `
CREATE TABLE accounts (
	id        INTEGER PRIMARY KEY AUTOINCREMENT,
	code_hash BLOB NOT NULL UNIQUE,
	declared  INTEGER NOT NULL DEFAULT 0 -- when the user took responsibility for what they share
);
CREATE TABLE sessions (
	token_hash BLOB PRIMARY KEY,
	account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
	used       INTEGER NOT NULL
);
CREATE TABLE shared (
	id         TEXT PRIMARY KEY,
	account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
	kind       TEXT NOT NULL,
	name       TEXT NOT NULL,
	author     TEXT NOT NULL,
	summary    TEXT NOT NULL,
	search     TEXT NOT NULL,
	size       INTEGER NOT NULL,
	created    INTEGER NOT NULL,
	updated    INTEGER NOT NULL
);
CREATE INDEX shared_updated ON shared(updated);
CREATE INDEX shared_account ON shared(account_id);
CREATE TABLE documents (
	shared_id TEXT PRIMARY KEY REFERENCES shared(id) ON DELETE CASCADE,
	doc       BLOB NOT NULL
);
CREATE TABLE shared_tags (
	shared_id TEXT NOT NULL REFERENCES shared(id) ON DELETE CASCADE,
	key       TEXT NOT NULL,
	tag       TEXT NOT NULL,
	PRIMARY KEY (shared_id, key)
);
CREATE INDEX shared_tags_key ON shared_tags(key);
`

// steps[i] leads from version i+1 to i+2.
var steps = []string{
	"ALTER TABLE shared ADD COLUMN private INTEGER NOT NULL DEFAULT 0",
	`CREATE TABLE synced (
		account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
		id         TEXT NOT NULL, -- the project's own, the same in every browser
		name       TEXT NOT NULL,
		version    TEXT NOT NULL, -- another one with every upload
		modified   INTEGER NOT NULL,
		size       INTEGER NOT NULL,
		doc        BLOB NOT NULL,
		PRIMARY KEY (account_id, id)
	)`,
	`ALTER TABLE accounts ADD COLUMN alias TEXT NOT NULL DEFAULT '';
	 ALTER TABLE accounts ADD COLUMN color TEXT NOT NULL DEFAULT ''`,
	`ALTER TABLE shared ADD COLUMN removed TEXT NOT NULL DEFAULT ''; -- why it was taken down (moderate.go)
	 CREATE TABLE blocked (
		key    TEXT PRIMARY KEY, -- voice.Key
		name   TEXT NOT NULL,    -- only to tell them apart
		reason TEXT NOT NULL,
		since  INTEGER NOT NULL
	 )`,
	`CREATE TABLE reports (
		id        INTEGER PRIMARY KEY AUTOINCREMENT,
		code_hash BLOB NOT NULL UNIQUE,
		shared_id TEXT NOT NULL, -- "" = about no item; the item may be gone
		name      TEXT NOT NULL, -- of the item
		text      TEXT NOT NULL,
		answer    TEXT NOT NULL DEFAULT '',
		created   INTEGER NOT NULL,
		closed    INTEGER NOT NULL DEFAULT 0
	)`,
}

// Open opens the database at path and creates it if there is none.
func Open(path string) (*Store, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, fmt.Errorf("create database folder: %w", err)
	}
	db, err := sql.Open("sqlite3", "file:"+path+"?_journal_mode=WAL&_busy_timeout=5000&_foreign_keys=on&_txlock=immediate")
	if err != nil {
		return nil, fmt.Errorf("open database: %w", err)
	}
	s := &Store{db: db, now: time.Now}
	if err := s.migrate(); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

func (s *Store) migrate() error {
	return s.tx(func(tx *sql.Tx) error {
		var version int
		if err := tx.QueryRow("PRAGMA user_version").Scan(&version); err != nil {
			return fmt.Errorf("read database version: %w", err)
		}
		latest := len(steps) + 1
		if version > latest {
			return fmt.Errorf("the database has version %d, this server knows up to %d", version, latest)
		}
		if version == 0 {
			if _, err := tx.Exec(schema); err != nil {
				return fmt.Errorf("create tables: %w", err)
			}
			version = 1
		}
		for ; version < latest; version++ {
			if _, err := tx.Exec(steps[version-1]); err != nil {
				return fmt.Errorf("update tables to version %d: %w", version+1, err)
			}
		}
		if _, err := tx.Exec(fmt.Sprintf("PRAGMA user_version = %d", latest)); err != nil {
			return fmt.Errorf("set database version: %w", err)
		}
		return nil
	})
}

func (s *Store) Close() error { return s.db.Close() }

func (s *Store) tx(fn func(*sql.Tx) error) error {
	tx, err := s.db.Begin()
	if err != nil {
		return fmt.Errorf("begin: %w", err)
	}
	defer tx.Rollback()
	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit()
}

// --- Accounts ---

func newCode() (string, error) {
	out := make([]string, codeWords)
	for i := range out {
		n, err := rand.Int(rand.Reader, big.NewInt(int64(len(words))))
		if err != nil {
			return "", fmt.Errorf("random word: %w", err)
		}
		out[i] = words[n.Int64()]
	}
	return strings.Join(out, " "), nil
}

// ParseCode tidies a typed code. The error is meant for the user.
func ParseCode(typed string) (string, error) {
	got := strings.FieldsFunc(strings.ToLower(typed), func(r rune) bool { return r < 'a' || r > 'z' })
	for _, w := range got {
		if !isWord[w] {
			return "", fmt.Errorf("%q is not a word codes are made of", clip(w, 20))
		}
	}
	if len(got) != codeWords {
		return "", fmt.Errorf("a code has %d words, this has %d", codeWords, len(got))
	}
	return strings.Join(got, " "), nil
}

// hashCode is slow on purpose: 66 bits of code are few enough to be worth
// trying if the file ever leaks. The salt is fixed, as the hash has to find
// the account; the codes are random, so no two people share one.
func hashCode(code string) ([]byte, error) {
	return pbkdf2.Key(sha256.New, code, []byte("openpatches account code v1"), 200_000, 32)
}

func hashToken(token string) []byte {
	h := sha256.Sum256([]byte(token))
	return h[:]
}

// CreateAccount returns the code, which is shown once and never again, and a
// session token.
func (s *Store) CreateAccount() (code, token string, err error) {
	if code, err = newCode(); err != nil {
		return "", "", err
	}
	hash, err := hashCode(code)
	if err != nil {
		return "", "", fmt.Errorf("hash code: %w", err)
	}
	err = s.tx(func(tx *sql.Tx) error {
		res, err := tx.Exec("INSERT INTO accounts (code_hash) VALUES (?)", hash)
		if err != nil {
			return fmt.Errorf("create account: %w", err)
		}
		id, err := res.LastInsertId()
		if err != nil {
			return fmt.Errorf("create account: %w", err)
		}
		token, err = s.newSession(tx, id)
		return err
	})
	if err != nil {
		return "", "", err
	}
	return code, token, nil
}

// Login returns a new session token for a code from ParseCode.
func (s *Store) Login(code string) (token string, err error) {
	hash, err := hashCode(code)
	if err != nil {
		return "", fmt.Errorf("hash code: %w", err)
	}
	err = s.tx(func(tx *sql.Tx) error {
		var id int64
		err := tx.QueryRow("SELECT id FROM accounts WHERE code_hash = ?", hash).Scan(&id)
		if errors.Is(err, sql.ErrNoRows) {
			return ErrCode
		}
		if err != nil {
			return fmt.Errorf("find account: %w", err)
		}
		token, err = s.newSession(tx, id)
		return err
	})
	return token, err
}

func (s *Store) newSession(tx *sql.Tx, account int64) (string, error) {
	now := s.now()
	if _, err := tx.Exec("DELETE FROM sessions WHERE used < ?", now.Add(-sessionIdle).Unix()); err != nil {
		return "", fmt.Errorf("drop old sessions: %w", err)
	}
	token := rand.Text()
	if _, err := tx.Exec("INSERT INTO sessions (token_hash, account_id, used) VALUES (?, ?, ?)",
		hashToken(token), account, now.Unix()); err != nil {
		return "", fmt.Errorf("create session: %w", err)
	}
	return token, nil
}

// Account returns whose token it is, or ErrNotFound.
func (s *Store) Account(token string) (int64, error) {
	var id, used int64
	hash, now := hashToken(token), s.now()
	err := s.db.QueryRow("SELECT account_id, used FROM sessions WHERE token_hash = ? AND used >= ?",
		hash, now.Add(-sessionIdle).Unix()).Scan(&id, &used)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, ErrNotFound
	}
	if err != nil {
		return 0, fmt.Errorf("find session: %w", err)
	}
	// Once a day is enough to keep a session alive.
	if now.Unix()-used > 24*3600 {
		if _, err := s.db.Exec("UPDATE sessions SET used = ? WHERE token_hash = ?", now.Unix(), hash); err != nil {
			return 0, fmt.Errorf("renew session: %w", err)
		}
	}
	return id, nil
}

func (s *Store) Logout(token string) error {
	if _, err := s.db.Exec("DELETE FROM sessions WHERE token_hash = ?", hashToken(token)); err != nil {
		return fmt.Errorf("end session: %w", err)
	}
	return nil
}

// DeleteAccount removes the account and everything it has stored.
func (s *Store) DeleteAccount(account int64) error {
	if _, err := s.db.Exec("DELETE FROM accounts WHERE id = ?", account); err != nil {
		return fmt.Errorf("delete account: %w", err)
	}
	return nil
}

// Profile is what the user has told about themselves.
type Profile struct {
	Declared bool   `json:"declared"` // to be responsible for what they share
	Alias    string `json:"alias"`    // the name others see; "" = none chosen
	Color    string `json:"color"`
	Reports  *int   `json:"reports,omitempty"` // how many are open; only for the reserved account
}

func (s *Store) Profile(account int64) (Profile, error) {
	var p Profile
	if err := s.db.QueryRow("SELECT declared > 0, alias, color FROM accounts WHERE id = ?", account).Scan(&p.Declared, &p.Alias, &p.Color); err != nil {
		return p, fmt.Errorf("read account: %w", err)
	}
	return p, nil
}

// SetName refuses a name that is reserved and held by another account.
func (s *Store) SetName(account int64, alias, color string) error {
	return s.tx(func(tx *sql.Tx) error {
		if hasPrefixFold(alias, s.reserved) {
			switch holder, err := s.holder(tx); {
			case err != nil:
				return err
			case holder != 0 && holder != account:
				return ErrTaken
			}
		}
		if _, err := tx.Exec("UPDATE accounts SET alias = ?, color = ? WHERE id = ?", alias, color, account); err != nil {
			return fmt.Errorf("name account: %w", err)
		}
		return nil
	})
}

// Reserve keeps names that begin like this for one account, the first to take
// one. Names prove nothing otherwise: anybody can choose any. Call it before
// the store is used.
func (s *Store) Reserve(prefix string) { s.reserved = prefix }

// HoldsReserved tells whether the account is the one with the reserved name.
func (s *Store) HoldsReserved(account int64) (bool, error) {
	holder, err := s.holder(s.db)
	return err == nil && holder != 0 && holder == account, err
}

// holder returns the account with the reserved name, or 0. If several took it
// before it was reserved, it is the oldest.
func (s *Store) holder(db interface {
	QueryRow(query string, args ...any) *sql.Row
}) (id int64, err error) {
	if s.reserved == "" {
		return 0, nil
	}
	err = db.QueryRow("SELECT id FROM accounts WHERE lower(substr(alias, 1, length(?1))) = lower(?1) ORDER BY id LIMIT 1", s.reserved).Scan(&id)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, nil
	}
	if err != nil {
		return 0, fmt.Errorf("find the reserved name: %w", err)
	}
	return id, nil
}

func hasPrefixFold(s, prefix string) bool {
	return prefix != "" && len(s) >= len(prefix) && strings.EqualFold(s[:len(prefix)], prefix)
}

// Declare records that declaration, once.
func (s *Store) Declare(account int64) error {
	if _, err := s.db.Exec("UPDATE accounts SET declared = ? WHERE id = ? AND declared = 0", s.now().Unix(), account); err != nil {
		return fmt.Errorf("record declaration: %w", err)
	}
	return nil
}

// --- Published items ---

// Publish stores a new item, or a new version of the item `id` if that is
// set and belongs to the account. The account must have declared to be
// responsible for it, unless it is private. A new version cannot change who
// sees the item, so nothing private gets out by mistake.
func (s *Store) Publish(account int64, id string, it Item, doc []byte) (Item, error) {
	now := s.now().UnixMilli()
	it.Size, it.Updated, it.Mine = len(doc), now, true
	search := strings.ToLower(it.Name + "\n" + it.Author + "\n" + strings.Join(it.Tags, "\n"))
	err := s.tx(func(tx *sql.Tx) error {
		var declared int64
		if err := tx.QueryRow("SELECT declared FROM accounts WHERE id = ?", account).Scan(&declared); err != nil {
			return fmt.Errorf("read account: %w", err)
		}
		if declared == 0 && !it.Private {
			return ErrDeclare
		}
		if !it.Private {
			if err := refuseBlocked(tx, doc); err != nil {
				return err
			}
		}
		if err := hasRoom(tx, account, len(doc), id, ""); err != nil {
			return err
		}
		if id != "" {
			var removed string
			err := tx.QueryRow("SELECT created, removed FROM shared WHERE id = ? AND account_id = ? AND kind = ? AND private = ?", id, account, it.Kind, it.Private).Scan(&it.Created, &removed)
			if errors.Is(err, sql.ErrNoRows) {
				return ErrNotFound
			}
			if err != nil {
				return fmt.Errorf("find item: %w", err)
			}
			if removed != "" {
				return TakenDown("“" + it.Name + "” was taken down: " + removed)
			}
			it.ID = id
		} else {
			var count int
			if err := tx.QueryRow("SELECT COUNT(*) FROM shared WHERE account_id = ?", account).Scan(&count); err != nil {
				return fmt.Errorf("count items: %w", err)
			}
			if count >= maxPerAccount {
				return ErrFull
			}
			it.ID, it.Created = strings.ToLower(rand.Text()[:12]), now
		}
		if _, err := tx.Exec(`INSERT INTO shared (id, account_id, kind, name, author, summary, search, size, created, updated, private)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT(id) DO UPDATE SET name = excluded.name, author = excluded.author, summary = excluded.summary,
				search = excluded.search, size = excluded.size, updated = excluded.updated`,
			it.ID, account, it.Kind, it.Name, it.Author, string(it.Summary), search, it.Size, it.Created, it.Updated, it.Private); err != nil {
			return fmt.Errorf("store item: %w", err)
		}
		if _, err := tx.Exec("INSERT OR REPLACE INTO documents (shared_id, doc) VALUES (?, ?)", it.ID, doc); err != nil {
			return fmt.Errorf("store document: %w", err)
		}
		if _, err := tx.Exec("DELETE FROM shared_tags WHERE shared_id = ?", it.ID); err != nil {
			return fmt.Errorf("clear tags: %w", err)
		}
		for _, tag := range it.Tags {
			if _, err := tx.Exec("INSERT INTO shared_tags (shared_id, key, tag) VALUES (?, ?, ?)", it.ID, strings.ToLower(tag), tag); err != nil {
				return fmt.Errorf("store tag: %w", err)
			}
		}
		return nil
	})
	if err != nil {
		return Item{}, err
	}
	return it, nil
}

// hasRoom tells whether a document of that size fits, in the account and in
// all. It replaces the shared item or the synced project named, if any.
func hasRoom(tx *sql.Tx, account int64, size int, shared, synced string) error {
	var total, own int64
	if err := tx.QueryRow(`SELECT COALESCE(SUM(size), 0), COALESCE(SUM(size) FILTER (WHERE account_id = ?1), 0) FROM (
			SELECT account_id, size FROM shared WHERE id <> ?2
			UNION ALL SELECT account_id, size FROM synced WHERE account_id <> ?1 OR id <> ?3)`,
		account, shared, synced).Scan(&total, &own); err != nil {
		return fmt.Errorf("measure documents: %w", err)
	}
	if total+int64(size) > maxTotalBytes || own+int64(size) > maxAccountBytes {
		return ErrFull
	}
	return nil
}

// visible is the condition for what an account (0 = nobody) may see.
const visible = "((private = 0 AND removed = '') OR account_id = ?)"

// List returns the newest matching items first, and whether there are more.
func (s *Store) List(q Query) (items []Item, more bool, err error) {
	where, args := []string{visible}, []any{q.Account, q.Account}
	and := func(cond string, arg any) { where, args = append(where, cond), append(args, arg) }
	for _, word := range strings.Fields(strings.ToLower(q.Text)) {
		and("instr(search, ?) > 0", word)
	}
	for _, tag := range q.Tags {
		and("id IN (SELECT shared_id FROM shared_tags WHERE key = ?)", strings.ToLower(tag))
	}
	if q.Kind != "" {
		and("kind = ?", q.Kind)
	}
	if q.Mine {
		and("account_id = ?", q.Account)
	}
	args = append(args, q.Limit+1, q.Offset)
	rows, err := s.db.Query(`SELECT id, kind, name, author, summary, size, created, updated, private, removed, account_id = ?,
			(SELECT COALESCE(json_group_array(tag), '[]') FROM (SELECT tag FROM shared_tags WHERE shared_id = shared.id ORDER BY key))
		FROM shared WHERE `+strings.Join(where, " AND ")+` ORDER BY updated DESC, id LIMIT ? OFFSET ?`, args...)
	if err != nil {
		return nil, false, fmt.Errorf("list items: %w", err)
	}
	defer rows.Close()
	items = []Item{}
	for rows.Next() {
		var it Item
		var summary, tags string
		if err := rows.Scan(&it.ID, &it.Kind, &it.Name, &it.Author, &summary, &it.Size, &it.Created, &it.Updated, &it.Private, &it.Removed, &it.Mine, &tags); err != nil {
			return nil, false, fmt.Errorf("read item: %w", err)
		}
		it.Summary = json.RawMessage(summary)
		if err := json.Unmarshal([]byte(tags), &it.Tags); err != nil {
			return nil, false, fmt.Errorf("read tags: %w", err)
		}
		items = append(items, it)
	}
	if err := rows.Err(); err != nil {
		return nil, false, fmt.Errorf("list items: %w", err)
	}
	if len(items) > q.Limit {
		return items[:q.Limit], true, nil
	}
	return items, false, nil
}

// Tags returns the most used tags of what the account may see.
func (s *Store) Tags(account int64, limit int) ([]TagCount, error) {
	rows, err := s.db.Query("SELECT MIN(tag), COUNT(*) AS n FROM shared_tags WHERE shared_id IN (SELECT id FROM shared WHERE "+visible+") GROUP BY key ORDER BY n DESC, key LIMIT ?", account, limit)
	if err != nil {
		return nil, fmt.Errorf("list tags: %w", err)
	}
	defer rows.Close()
	out := []TagCount{}
	for rows.Next() {
		var t TagCount
		if err := rows.Scan(&t.Tag, &t.Count); err != nil {
			return nil, fmt.Errorf("read tag: %w", err)
		}
		out = append(out, t)
	}
	return out, rows.Err()
}

// Document returns what was published, as JSON, if the account may see it.
func (s *Store) Document(account int64, id string) ([]byte, error) {
	var doc []byte
	err := s.db.QueryRow("SELECT doc FROM documents JOIN shared ON shared.id = shared_id WHERE shared_id = ? AND "+visible, id, account).Scan(&doc)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, fmt.Errorf("read document: %w", err)
	}
	return doc, nil
}

// Delete removes an item of the account.
func (s *Store) Delete(account int64, id string) error {
	res, err := s.db.Exec("DELETE FROM shared WHERE id = ? AND account_id = ?", id, account)
	if err != nil {
		return fmt.Errorf("delete item: %w", err)
	}
	if n, err := res.RowsAffected(); err != nil {
		return fmt.Errorf("delete item: %w", err)
	} else if n == 0 {
		return ErrNotFound
	}
	return nil
}
