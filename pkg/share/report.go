package share

import (
	"crypto/rand"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
	"unicode"
)

// A report is a message to the operator, about a shared item or not, from
// somebody who needs no account and is asked for no address. A code lets them
// read the answer.

const (
	maxReport   = 2000 // characters
	maxOpen     = 200
	keepClosed  = 90 * 24 * time.Hour
	reportCode  = 16 // letters and digits, 80 bits
	reportGroup = 4
)

// ErrBusy: too many reports are open.
var ErrBusy = errors.New("too many reports")

type Report struct {
	Number  int64  `json:"-"`
	Item    string `json:"-"` // the item it is about, or ""
	Name    string `json:"item,omitempty"`
	Text    string `json:"text"`
	Answer  string `json:"answer,omitempty"`
	Created int64  `json:"created"` // Unix milliseconds
	Closed  bool   `json:"closed"`
}

// Report stores a message and returns the code for its answer.
func (s *Store) Report(item, text string) (code string, err error) {
	code = rand.Text()[:reportCode]
	err = s.tx(func(tx *sql.Tx) error {
		var name string
		if item != "" {
			err := tx.QueryRow("SELECT name FROM shared WHERE id = ? AND "+visible, item, 0).Scan(&name)
			if errors.Is(err, sql.ErrNoRows) {
				return ErrNotFound
			}
			if err != nil {
				return fmt.Errorf("find item: %w", err)
			}
		}
		var open int
		if err := tx.QueryRow("SELECT COUNT(*) FROM reports WHERE closed = 0").Scan(&open); err != nil {
			return fmt.Errorf("count reports: %w", err)
		}
		if open >= maxOpen {
			return ErrBusy
		}
		if _, err := tx.Exec("INSERT INTO reports (code_hash, shared_id, name, text, created) VALUES (?, ?, ?, ?, ?)",
			hashToken(code), item, name, text, s.now().UnixMilli()); err != nil {
			return fmt.Errorf("store report: %w", err)
		}
		return nil
	})
	if err != nil {
		return "", err
	}
	var groups []string
	for i := 0; i < reportCode; i += reportGroup {
		groups = append(groups, code[i:i+reportGroup])
	}
	return strings.Join(groups, "-"), nil
}

const reportColumns = "SELECT id, shared_id, name, text, answer, created, closed > 0 FROM reports "

func scanReport(row interface{ Scan(...any) error }) (r Report, err error) {
	err = row.Scan(&r.Number, &r.Item, &r.Name, &r.Text, &r.Answer, &r.Created, &r.Closed)
	if errors.Is(err, sql.ErrNoRows) {
		return r, ErrNotFound
	}
	if err != nil {
		return r, fmt.Errorf("read report: %w", err)
	}
	return r, nil
}

// ReportOf returns the report that the code was given for.
func (s *Store) ReportOf(code string) (Report, error) {
	code = strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToUpper(r)
		}
		return -1
	}, code)
	return scanReport(s.db.QueryRow(reportColumns+"WHERE code_hash = ?", hashToken(code)))
}

func (s *Store) reportNumber(n string) (Report, error) {
	return scanReport(s.db.QueryRow(reportColumns+"WHERE id = ?", n))
}

func (s *Store) reports() (all []Report, err error) {
	rows, err := s.db.Query(reportColumns + "ORDER BY closed > 0, id")
	if err != nil {
		return nil, fmt.Errorf("list reports: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		r, err := scanReport(rows)
		if err != nil {
			return nil, err
		}
		all = append(all, r)
	}
	return all, rows.Err()
}

func (s *Store) openReports() (n int, err error) {
	if err := s.db.QueryRow("SELECT COUNT(*) FROM reports WHERE closed = 0").Scan(&n); err != nil {
		return 0, fmt.Errorf("count reports: %w", err)
	}
	return n, nil
}

// Tidy deletes the reports that were closed long enough ago. Call it daily.
func (s *Store) Tidy() error {
	if _, err := s.db.Exec("DELETE FROM reports WHERE closed > 0 AND closed < ?", s.now().Add(-keepClosed).UnixMilli()); err != nil {
		return fmt.Errorf("delete old reports: %w", err)
	}
	return nil
}

// cleanText is clean for a text of several lines.
func cleanText(s string, n int) string {
	var lines []string
	for line := range strings.Lines(strings.ReplaceAll(s, "\r\n", "\n")) {
		line = clean(line, n)
		if line == "" && (len(lines) == 0 || lines[len(lines)-1] == "") {
			continue
		}
		lines = append(lines, line)
	}
	return strings.TrimSpace(clip(strings.Join(lines, "\n"), n))
}

func (a *API) report(w http.ResponseWriter, r *http.Request) {
	var req struct{ Item, Text string }
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<10)).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "The request is not readable JSON")
		return
	}
	if n := len([]rune(strings.TrimSpace(req.Text))); n > maxReport {
		refuse(w, http.StatusBadRequest, fmt.Sprintf("A message may have %d characters, this has %d", maxReport, n))
		return
	}
	text := cleanText(req.Text, maxReport)
	if text == "" {
		refuse(w, http.StatusBadRequest, "Write what it is about")
		return
	}
	if !a.allowed(w, r, a.reports) {
		return
	}
	code, err := a.store.Report(req.Item, text)
	if errors.Is(err, ErrBusy) {
		refuse(w, http.StatusServiceUnavailable, "There are too many messages waiting. Try again in a few days")
		return
	}
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusCreated, map[string]string{"code": code})
}

// answer takes the code in the body, so that it is in no log.
func (a *API) answer(w http.ResponseWriter, r *http.Request) {
	var req struct{ Code string }
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "No code given")
		return
	}
	if !a.allowed(w, r, a.answers) {
		return
	}
	report, err := a.store.ReportOf(req.Code)
	if errors.Is(err, ErrNotFound) {
		refuse(w, http.StatusNotFound, "There is no message with that code. Closed ones are deleted after 90 days")
		return
	}
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, report)
}

func (m *moderator) listReports() error {
	all, err := m.store.reports()
	if err != nil {
		return err
	}
	for _, r := range all {
		state := "open"
		if r.Answer != "" {
			state = "answered"
		}
		if r.Closed {
			state = "closed"
		}
		m.say("%4d  %s  %-8s  %s", r.Number, time.UnixMilli(r.Created).Format(time.DateOnly), state, clip(clean(r.Text, maxReport), 60))
	}
	if len(all) == 0 {
		m.say("No reports.")
	}
	return nil
}

func (m *moderator) showReport(number string) error {
	r, err := m.store.reportNumber(number)
	if err != nil {
		return err
	}
	m.say("Report %d of %s", r.Number, time.UnixMilli(r.Created).Format(time.DateTime))
	if r.Item != "" {
		m.say("About %s  %s", r.Item, r.Name)
	}
	m.say("\n%s", r.Text)
	if r.Answer != "" {
		m.say("\nYour answer:\n%s", r.Answer)
	}
	if r.Closed {
		m.say("\nClosed.")
	}
	return nil
}
