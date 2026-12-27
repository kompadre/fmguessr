package share

import (
	"crypto/rand"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strings"
)

// Synced is a project kept the same in all browsers of one account. Nobody
// else sees it, and it is not among the shared items.
type Synced struct {
	ID       string          `json:"id"`
	Name     string          `json:"name"`
	Version  string          `json:"version"`
	Modified int64           `json:"modified"` // when the user last changed it, Unix milliseconds
	Size     int             `json:"size"`
	Doc      json.RawMessage `json:"doc,omitempty"`
}

// ErrOutdated: the project has another version than the one a change is
// based on.
var ErrOutdated = errors.New("outdated")

var syncedID = regexp.MustCompile(`^[\w-]{1,64}$`)

// PutSynced stores a version made from the version `base`, "" for none. If
// the project has another one by now, it returns that with ErrOutdated.
func (s *Store) PutSynced(account int64, base string, p Synced) (Synced, error) {
	if now := s.now().UnixMilli(); p.Modified <= 0 || p.Modified > now {
		p.Modified = now
	}
	doc := []byte(p.Doc)
	p.Size, p.Doc = len(doc), nil
	var current Synced
	err := s.tx(func(tx *sql.Tx) error {
		var err error
		current, err = scanSynced(tx.QueryRow("SELECT id, name, version, modified, size, NULL FROM synced WHERE account_id = ? AND id = ?", account, p.ID))
		switch {
		case errors.Is(err, ErrNotFound):
			if base != "" {
				return ErrNotFound // removed elsewhere
			}
			var count int
			if err := tx.QueryRow("SELECT COUNT(*) FROM synced WHERE account_id = ?", account).Scan(&count); err != nil {
				return fmt.Errorf("count synced projects: %w", err)
			}
			if count >= maxPerAccount {
				return ErrFull
			}
		case err != nil:
			return err
		case current.Version != base:
			return ErrOutdated
		}
		if err := hasRoom(tx, account, len(doc), "", p.ID); err != nil {
			return err
		}
		p.Version = strings.ToLower(rand.Text()[:16])
		if _, err := tx.Exec("INSERT OR REPLACE INTO synced (account_id, id, name, version, modified, size, doc) VALUES (?, ?, ?, ?, ?, ?, ?)",
			account, p.ID, p.Name, p.Version, p.Modified, p.Size, doc); err != nil {
			return fmt.Errorf("store synced project: %w", err)
		}
		return nil
	})
	if errors.Is(err, ErrOutdated) {
		return current, err
	}
	if err != nil {
		return Synced{}, err
	}
	return p, nil
}

func scanSynced(row interface{ Scan(...any) error }) (Synced, error) {
	var p Synced
	var doc []byte
	err := row.Scan(&p.ID, &p.Name, &p.Version, &p.Modified, &p.Size, &doc)
	if errors.Is(err, sql.ErrNoRows) {
		return p, ErrNotFound
	}
	if err != nil {
		return p, fmt.Errorf("read synced project: %w", err)
	}
	p.Doc = doc
	return p, nil
}

// ListSynced returns the account's projects without their documents, the
// last changed first.
func (s *Store) ListSynced(account int64) ([]Synced, error) {
	rows, err := s.db.Query("SELECT id, name, version, modified, size, NULL FROM synced WHERE account_id = ? ORDER BY modified DESC, id", account)
	if err != nil {
		return nil, fmt.Errorf("list synced projects: %w", err)
	}
	defer rows.Close()
	out := []Synced{}
	for rows.Next() {
		p, err := scanSynced(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

func (s *Store) GetSynced(account int64, id string) (Synced, error) {
	return scanSynced(s.db.QueryRow("SELECT id, name, version, modified, size, doc FROM synced WHERE account_id = ? AND id = ?", account, id))
}

func (s *Store) DeleteSynced(account int64, id string) error {
	if _, err := s.db.Exec("DELETE FROM synced WHERE account_id = ? AND id = ?", account, id); err != nil {
		return fmt.Errorf("delete synced project: %w", err)
	}
	return nil
}

// --- /api/synced ---

func (a *API) listSynced(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok {
		return
	}
	items, err := a.store.ListSynced(account)
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, map[string]any{"items": items})
}

func (a *API) getSynced(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok {
		return
	}
	p, err := a.store.GetSynced(account, r.PathValue("id"))
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, p)
}

func (a *API) putSynced(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok || !a.allowed(w, r, a.syncs) {
		return
	}
	var req struct {
		Name, Base string
		Modified   int64
		Doc        json.RawMessage
	}
	if !readBody(w, r, &req) {
		return
	}
	p := Synced{ID: r.PathValue("id"), Name: clean(req.Name, maxName), Modified: req.Modified}
	if p.Name == "" || !syncedID.MatchString(p.ID) {
		refuse(w, http.StatusBadRequest, "It needs a name and an id")
		return
	}
	kind, _, doc, err := checkDocument(req.Doc, true)
	if err == nil && kind != KindProject {
		err = errors.New("only projects are synced")
	}
	if err != nil {
		refuseDocument(w, err)
		return
	}
	p.Doc = doc
	p, err = a.store.PutSynced(account, req.Base, p)
	if errors.Is(err, ErrOutdated) {
		reply(w, http.StatusConflict, map[string]any{"error": "It has been changed in another place", "item": p})
		return
	}
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, p)
}

func (a *API) deleteSynced(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok {
		return
	}
	if err := a.store.DeleteSynced(account, r.PathValue("id")); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}
