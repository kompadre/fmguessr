package share

import (
	"bufio"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/kompadre/fmguessr/pkg/voice"
)

// Taking things down is for whoever can log in to the machine, with
// `server moderate`: there is no request for it that could be broken into.

// TakenDown refuses to publish something. It is the message for the user.
type TakenDown string

func (t TakenDown) Error() string { return string(t) }

// Voice is one of the DX7 voices in a document.
type Voice struct{ Name, Key string }

// voicesIn finds the voices of a document wherever they are, each sound once.
func voicesIn(doc []byte) (voices []Voice, err error) {
	var top any
	if err := json.Unmarshal(doc, &top); err != nil {
		return nil, fmt.Errorf("read document: %w", err)
	}
	seen := map[string]bool{}
	var walk func(v any, name string)
	walk = func(v any, name string) {
		switch v := v.(type) {
		case string:
			if data, ok := voice.Decode(v); ok {
				if key := voice.Key(data); !seen[key] {
					seen[key] = true
					voices = append(voices, Voice{Name: name, Key: key})
				}
			}
		case []any:
			for _, e := range v {
				walk(e, name)
			}
		case map[string]any:
			if own, ok := v["name"].(string); ok && clean(own, maxName) != "" {
				name = clean(own, maxName)
			}
			keys := make([]string, 0, len(v))
			for k := range v {
				keys = append(keys, k)
			}
			slices.Sort(keys) // the same order every time: they are picked by number
			for _, k := range keys {
				walk(v[k], name)
			}
		}
	}
	walk(top, "")
	return voices, nil
}

func refuseBlocked(tx *sql.Tx, doc []byte) error {
	blocked, err := blockedKeys(tx)
	if err != nil || len(blocked) == 0 {
		return err
	}
	voices, err := voicesIn(doc)
	if err != nil {
		return err
	}
	for _, v := range voices {
		if blocked[v.Key] {
			return TakenDown("The patch “" + v.Name + "” was taken down after a complaint and cannot be shared here")
		}
	}
	return nil
}

func blockedKeys(db interface {
	Query(query string, args ...any) (*sql.Rows, error)
}) (map[string]bool, error) {
	rows, err := db.Query("SELECT key FROM blocked")
	if err != nil {
		return nil, fmt.Errorf("list blocked voices: %w", err)
	}
	defer rows.Close()
	keys := map[string]bool{}
	for rows.Next() {
		var key string
		if err := rows.Scan(&key); err != nil {
			return nil, fmt.Errorf("read blocked voice: %w", err)
		}
		keys[key] = true
	}
	return keys, rows.Err()
}

// Blocked returns the keys of the voices that nobody may share.
func (s *Store) Blocked() (map[string]bool, error) { return blockedKeys(s.db) }

// Block refuses a voice from now on. What has it already stays.
func (s *Store) Block(v Voice, reason string) error {
	if _, err := s.db.Exec("INSERT INTO blocked (key, name, reason, since) VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET reason = excluded.reason",
		v.Key, v.Name, reason, s.now().Unix()); err != nil {
		return fmt.Errorf("block voice: %w", err)
	}
	return nil
}

func (s *Store) Unblock(key string) error {
	return s.one("DELETE FROM blocked WHERE key = ?", key)
}

// TakeDown hides a published item from everyone but its owner, who is told why.
func (s *Store) TakeDown(id, reason string) error {
	return s.one("UPDATE shared SET removed = ? WHERE id = ? AND private = 0", reason, id)
}

// Restore undoes TakeDown.
func (s *Store) Restore(id string) error {
	return s.one("UPDATE shared SET removed = '' WHERE id = ? AND private = 0 AND removed <> ''", id)
}

// one runs a change that has to find something.
func (s *Store) one(query string, args ...any) error {
	res, err := s.db.Exec(query, args...)
	if err != nil {
		return fmt.Errorf("moderate: %w", err)
	}
	if n, err := res.RowsAffected(); err != nil {
		return fmt.Errorf("moderate: %w", err)
	} else if n == 0 {
		return ErrNotFound
	}
	return nil
}

// published returns what has been shared with everyone, taken down or not.
func (s *Store) published() (items []Item, err error) {
	rows, err := s.db.Query("SELECT id, kind, name, author, updated, removed FROM shared WHERE private = 0 ORDER BY updated DESC, id")
	if err != nil {
		return nil, fmt.Errorf("list items: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var it Item
		if err := rows.Scan(&it.ID, &it.Kind, &it.Name, &it.Author, &it.Updated, &it.Removed); err != nil {
			return nil, fmt.Errorf("read item: %w", err)
		}
		items = append(items, it)
	}
	return items, rows.Err()
}

// voicesOf returns the voices of an item that was shared with everyone.
func (s *Store) voicesOf(id string) ([]Voice, error) {
	var doc []byte
	err := s.db.QueryRow("SELECT doc FROM documents JOIN shared ON shared.id = shared_id WHERE shared_id = ? AND private = 0", id).Scan(&doc)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, fmt.Errorf("read document: %w", err)
	}
	return voicesIn(doc)
}

const moderateHelp = `Usage: server moderate -db FILE COMMAND

  list [TEXT]             what is shared, newest first
  voices ITEM             the patches in it, with their keys
  codebook TEXT           patches of the codebook by name, with their keys
  remove ITEM [REASON]    hide it; its owner sees it with the reason
  restore ITEM            show it again
  block ITEM[/N] [REASON] refuse the sound of patch N in it from now on
  block KEY [REASON]      the same for a key from "voices" or "codebook"
  unblock KEY             allow it again
  blocked                 the sounds that are refused

  reports                 the messages from the site, open ones first
  show N                  one of them in full
  answer N TEXT           what its sender reads with their code
  close N                 done with it; deleted after 90 days
`

const defaultReason = "somebody else has a claim to it"

// Moderate runs one command for the operator. `codebook` finds patches of the
// codebook by name.
func Moderate(args []string, codebook func(text string) []Voice, in io.Reader, out io.Writer) error {
	if len(args) < 3 || args[0] != "-db" {
		fmt.Fprint(out, moderateHelp)
		return errors.New("not a command")
	}
	path, command, args := args[1], args[2], args[3:]
	if _, err := os.Stat(path); err != nil {
		return fmt.Errorf("no database: %w", err) // Open would make one
	}
	store, err := Open(path)
	if err != nil {
		return err
	}
	defer store.Close()
	m := &moderator{store: store, codebook: codebook, in: bufio.NewReader(in), out: out}
	err = m.run(command, args)
	if errors.Is(err, ErrNotFound) {
		return errors.New("there is nothing with that id or number (private items do not count)")
	}
	return err
}

type moderator struct {
	store    *Store
	codebook func(text string) []Voice
	in       *bufio.Reader
	out      io.Writer
}

func (m *moderator) say(format string, args ...any) { fmt.Fprintf(m.out, format+"\n", args...) }

func (m *moderator) run(command string, args []string) error {
	first, rest := "", ""
	if len(args) > 0 {
		first, rest = args[0], clean(strings.Join(args[1:], " "), maxQuery)
	}
	reason := rest
	if reason == "" {
		reason = defaultReason
	}
	switch command {
	case "list":
		return m.list(strings.ToLower(strings.Join(args, " ")))
	case "blocked":
		return m.listBlocked()
	case "reports":
		return m.listReports()
	}
	if first == "" {
		fmt.Fprint(m.out, moderateHelp)
		return errors.New("not a command")
	}
	switch command {
	case "voices":
		voices, err := m.store.voicesOf(first)
		if err != nil {
			return err
		}
		m.listVoices(voices)
	case "codebook":
		m.listVoices(m.codebook(strings.Join(args, " ")))
	case "remove":
		if err := m.store.TakeDown(first, reason); err != nil {
			return err
		}
		m.say("%s is hidden. Its owner sees: %s", first, reason)
	case "restore":
		return m.restore(first)
	case "block":
		return m.block(first, reason)
	case "unblock":
		if err := m.store.Unblock(first); err != nil {
			return err
		}
		m.say("%s may be shared again. What was hidden stays so until you restore it.", first)
	case "show":
		return m.showReport(first)
	case "answer":
		text := cleanText(strings.Join(args[1:], " "), maxReport)
		if text == "" {
			return errors.New("the answer is empty")
		}
		if err := m.store.one("UPDATE reports SET answer = ? WHERE id = ?", text, first); err != nil {
			return err
		}
		m.say("Answered. It stays open until: close %s", first)
	case "close":
		if err := m.store.one("UPDATE reports SET closed = ? WHERE id = ? AND closed = 0", m.store.now().UnixMilli(), first); err != nil {
			return err
		}
		m.say("Closed.")
	default:
		fmt.Fprint(m.out, moderateHelp)
		return fmt.Errorf("no command %q", command)
	}
	return nil
}

func (m *moderator) list(text string) error {
	items, err := m.store.published()
	if err != nil {
		return err
	}
	for _, it := range items {
		if strings.Contains(strings.ToLower(it.ID+" "+it.Name+" "+it.Author), text) {
			m.say("%s", line(it))
		}
	}
	return nil
}

func line(it Item) string {
	s := fmt.Sprintf("%s  %s  %-9s  %s", it.ID, time.UnixMilli(it.Updated).Format(time.DateOnly), it.Kind, it.Name)
	if it.Author != "" {
		s += " by " + it.Author
	}
	if it.Removed != "" {
		s += "  [HIDDEN: " + it.Removed + "]"
	}
	return s
}

func (m *moderator) listVoices(voices []Voice) {
	for i, v := range voices {
		m.say("%3d  %s  %s", i+1, v.Key, clean(v.Name, maxName))
	}
	if len(voices) == 0 {
		m.say("No DX7 patches.")
	}
}

func (m *moderator) listBlocked() error {
	rows, err := m.store.db.Query("SELECT key, name, reason, since FROM blocked ORDER BY since DESC, key")
	if err != nil {
		return fmt.Errorf("list blocked voices: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var key, name, reason string
		var since int64
		if err := rows.Scan(&key, &name, &reason, &since); err != nil {
			return fmt.Errorf("read blocked voice: %w", err)
		}
		m.say("%s  %s  %s: %s", key, time.Unix(since, 0).Format(time.DateOnly), name, reason)
	}
	return rows.Err()
}

func (m *moderator) restore(id string) error {
	voices, err := m.store.voicesOf(id)
	if err != nil {
		return err
	}
	blocked, err := m.store.Blocked()
	if err != nil {
		return err
	}
	for _, v := range voices {
		if blocked[v.Key] {
			return fmt.Errorf("the patch %q in it is blocked: unblock %s first", v.Name, v.Key)
		}
	}
	if err := m.store.Restore(id); err != nil {
		return err
	}
	m.say("%s can be seen again.", id)
	return nil
}

// find returns the voice meant by KEY, ITEM or ITEM/N.
func (m *moderator) find(what string) (Voice, error) {
	if isKey(what) {
		return Voice{Key: what, Name: "by key"}, nil
	}
	id, number, picked := strings.Cut(what, "/")
	voices, err := m.store.voicesOf(id)
	if err != nil {
		return Voice{}, err
	}
	if !picked && len(voices) == 1 {
		return voices[0], nil
	}
	n, err := strconv.Atoi(number)
	if err != nil || n < 1 || n > len(voices) {
		m.listVoices(voices)
		return Voice{}, fmt.Errorf("say which patch, 1 to %d: block %s/N", len(voices), id)
	}
	return voices[n-1], nil
}

func isKey(s string) bool {
	return len(s) == 16 && strings.Trim(s, "0123456789abcdef") == ""
}

func (m *moderator) block(what, reason string) error {
	v, err := m.find(what)
	if err != nil {
		return err
	}
	if err := m.store.Block(v, reason); err != nil {
		return err
	}
	m.say("%s (%s) cannot be shared any more.", v.Key, v.Name)

	items, err := m.store.published()
	if err != nil {
		return err
	}
	var with []Item
	for _, it := range items {
		if it.Removed != "" {
			continue
		}
		voices, err := m.store.voicesOf(it.ID)
		if errors.Is(err, ErrNotFound) {
			continue // deleted meanwhile
		}
		if err != nil {
			return err
		}
		if slices.ContainsFunc(voices, func(o Voice) bool { return o.Key == v.Key }) {
			with = append(with, it)
		}
	}
	if len(with) == 0 {
		m.say("Nothing that is shared has it.")
		return nil
	}
	m.say("Shared with this patch in it:")
	for _, it := range with {
		m.say("  %s", line(it))
	}
	fmt.Fprintf(m.out, "Hide these %d too? [y/N] ", len(with))
	answer, _ := m.in.ReadString('\n')
	if a := strings.ToLower(strings.TrimSpace(answer)); a != "y" && a != "yes" {
		m.say("They stay. Hide them one by one with: remove ITEM")
		return nil
	}
	for _, it := range with {
		if err := m.store.TakeDown(it.ID, reason); err != nil && !errors.Is(err, ErrNotFound) {
			return err
		}
	}
	m.say("Hidden.")
	return nil
}
