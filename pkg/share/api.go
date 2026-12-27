package share

import (
	"encoding/json"
	"errors"
	"log"
	"net"
	"net/http"
	"net/netip"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	maxBody   = 528 << 10 // the largest document (maxDoc) with its name and tags
	pageSize  = 24
	maxPage   = 100
	maxOffset = 10_000
	maxQuery  = 200
	listTags  = 60
)

// API serves a Store under /api/account, /api/login, /api/logout,
// /api/shared, /api/synced (sync.go) and /api/report (report.go).
type API struct {
	store    *Store
	accounts *limiter
	logins   *limiter
	writes   *limiter
	syncs    *limiter
	reports  *limiter
	answers  *limiter
	hashing  chan struct{} // codes are slow to hash: two at a time
}

func NewAPI(store *Store) *API {
	return &API{
		store:    store,
		accounts: newLimiter(5, time.Hour),
		logins:   newLimiter(10, 10*time.Minute),
		writes:   newLimiter(60, time.Hour),
		syncs:    newLimiter(300, time.Hour),
		reports:  newLimiter(5, time.Hour),
		answers:  newLimiter(20, 10*time.Minute),
		hashing:  make(chan struct{}, 2),
	}
}

func (a *API) Register(mux *http.ServeMux) {
	mux.HandleFunc("POST /api/account", a.createAccount)
	mux.HandleFunc("GET /api/account", a.describeAccount)
	mux.HandleFunc("PUT /api/account", a.nameAccount)
	mux.HandleFunc("DELETE /api/account", a.deleteAccount)
	mux.HandleFunc("POST /api/login", a.login)
	mux.HandleFunc("POST /api/logout", a.logout)
	mux.HandleFunc("GET /api/shared", a.list)
	mux.HandleFunc("POST /api/shared", a.publish)
	mux.HandleFunc("GET /api/shared/tags", a.tags)
	mux.HandleFunc("GET /api/shared/{id}", a.document)
	mux.HandleFunc("PUT /api/shared/{id}", a.publish)
	mux.HandleFunc("DELETE /api/shared/{id}", a.remove)
	mux.HandleFunc("POST /api/report", a.report)
	mux.HandleFunc("POST /api/report/answer", a.answer)
	mux.HandleFunc("GET /api/synced", a.listSynced)
	mux.HandleFunc("GET /api/synced/{id}", a.getSynced)
	mux.HandleFunc("PUT /api/synced/{id}", a.putSynced)
	mux.HandleFunc("DELETE /api/synced/{id}", a.deleteSynced)
}

func reply(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(body)
}

func refuse(w http.ResponseWriter, status int, message string) {
	reply(w, status, map[string]string{"error": message})
}

// fail answers for an error of the store.
func fail(w http.ResponseWriter, err error) {
	var down TakenDown
	switch {
	case errors.As(err, &down):
		refuse(w, http.StatusUnavailableForLegalReasons, down.Error())
	case errors.Is(err, ErrNotFound):
		refuse(w, http.StatusNotFound, "There is no such item, or it is not yours")
	case errors.Is(err, ErrDeclare):
		refuse(w, http.StatusForbidden, "Declare first that you are responsible for what you share")
	case errors.Is(err, ErrTaken):
		refuse(w, http.StatusConflict, "That name is taken")
	case errors.Is(err, ErrFull):
		refuse(w, http.StatusInsufficientStorage, "There is no room for more: remove something you shared or saved before")
	default:
		log.Printf("share: %v", err)
		refuse(w, http.StatusInternalServerError, "The server could not do that")
	}
}

func (a *API) allowed(w http.ResponseWriter, r *http.Request, l *limiter) bool {
	if l.allow(clientKey(r)) {
		return true
	}
	refuse(w, http.StatusTooManyRequests, "Too many tries, wait a while")
	return false
}

func bearer(r *http.Request) string {
	token, _ := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	return token
}

// account returns who asks. With `must`, it answers the request itself if
// that is nobody.
func (a *API) account(w http.ResponseWriter, r *http.Request, must bool) (id int64, ok bool) {
	if token := bearer(r); token != "" {
		id, err := a.store.Account(token)
		if err == nil {
			return id, true
		}
		if !errors.Is(err, ErrNotFound) {
			fail(w, err)
			return 0, false
		}
	}
	if must {
		refuse(w, http.StatusUnauthorized, "Log in first")
		return 0, false
	}
	return 0, true
}

// OnlyReserved lets only the account with the reserved name (Store.Reserve)
// through to a handler.
func (a *API) OnlyReserved(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id, ok := a.account(w, r, true)
		if !ok {
			return
		}
		switch may, err := a.store.HoldsReserved(id); {
		case err != nil:
			fail(w, err)
		case !may:
			refuse(w, http.StatusForbidden, "This is not open to your account")
		default:
			next.ServeHTTP(w, r)
		}
	})
}

func (a *API) createAccount(w http.ResponseWriter, r *http.Request) {
	if !a.allowed(w, r, a.accounts) {
		return
	}
	a.hashing <- struct{}{}
	defer func() { <-a.hashing }()
	code, token, err := a.store.CreateAccount()
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusCreated, map[string]string{"code": code, "token": token})
}

func (a *API) describeAccount(w http.ResponseWriter, r *http.Request) {
	id, ok := a.account(w, r, true)
	if !ok {
		return
	}
	p, err := a.store.Profile(id)
	if err != nil {
		fail(w, err)
		return
	}
	operator, err := a.store.HoldsReserved(id)
	if err == nil && operator {
		var n int
		n, err = a.store.openReports()
		p.Reports = &n
	}
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, p)
}

var isColor = regexp.MustCompile(`^#[0-9a-f]{6}$`).MatchString

func (a *API) nameAccount(w http.ResponseWriter, r *http.Request) {
	id, ok := a.account(w, r, true)
	if !ok || !a.allowed(w, r, a.syncs) {
		return
	}
	var req struct{ Alias, Color string }
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "The request is not readable JSON")
		return
	}
	if req.Color != "" && !isColor(req.Color) {
		refuse(w, http.StatusBadRequest, "That is not a colour")
		return
	}
	if err := a.store.SetName(id, clean(req.Alias, maxAuthor), req.Color); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (a *API) deleteAccount(w http.ResponseWriter, r *http.Request) {
	id, ok := a.account(w, r, true)
	if !ok {
		return
	}
	if err := a.store.DeleteAccount(id); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (a *API) login(w http.ResponseWriter, r *http.Request) {
	var req struct{ Code string }
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<10)).Decode(&req); err != nil {
		refuse(w, http.StatusBadRequest, "No code given")
		return
	}
	code, err := ParseCode(req.Code)
	if err != nil {
		refuse(w, http.StatusBadRequest, "That code cannot be right: "+err.Error())
		return
	}
	if !a.allowed(w, r, a.logins) {
		return
	}
	a.hashing <- struct{}{}
	defer func() { <-a.hashing }()
	token, err := a.store.Login(code)
	if errors.Is(err, ErrCode) {
		refuse(w, http.StatusUnauthorized, "There is no account with that code")
		return
	}
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, map[string]string{"token": token})
}

func (a *API) logout(w http.ResponseWriter, r *http.Request) {
	if err := a.store.Logout(bearer(r)); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (a *API) list(w http.ResponseWriter, r *http.Request) {
	params := r.URL.Query()
	number := func(name string, fallback, most int) int {
		n, err := strconv.Atoi(params.Get(name))
		if err != nil || n < 0 {
			return fallback
		}
		return min(n, most)
	}
	q := Query{
		Text: clean(params.Get("q"), maxQuery), Tags: cleanTags(params["tag"]), Kind: params.Get("kind"),
		Mine: params.Get("mine") == "1", Limit: max(1, number("limit", pageSize, maxPage)), Offset: number("offset", 0, maxOffset),
	}
	var ok bool
	if q.Account, ok = a.account(w, r, q.Mine); !ok {
		return
	}
	items, more, err := a.store.List(q)
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, map[string]any{"items": items, "more": more})
}

func (a *API) tags(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, false)
	if !ok {
		return
	}
	tags, err := a.store.Tags(account, listTags)
	if err != nil {
		fail(w, err)
		return
	}
	reply(w, http.StatusOK, map[string]any{"tags": tags})
}

func (a *API) document(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, false)
	if !ok {
		return
	}
	doc, err := a.store.Document(account, r.PathValue("id"))
	if err != nil {
		fail(w, err)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "private, no-cache")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	_, _ = w.Write(doc)
}

// readBody reads a request with a document in it, but never more than
// maxBody. If it cannot, it answers itself.
func readBody(w http.ResponseWriter, r *http.Request, into any) bool {
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody)).Decode(into)
	var tooBig *http.MaxBytesError
	switch {
	case errors.As(err, &tooBig):
		refuseDocument(w, errTooBig)
	case err != nil:
		refuse(w, http.StatusBadRequest, "The request is not readable JSON")
	}
	return err == nil
}

// refuseDocument answers for an error of checkDocument.
func refuseDocument(w http.ResponseWriter, err error) {
	status := http.StatusBadRequest
	if errors.Is(err, errTooBig) {
		status = http.StatusRequestEntityTooLarge
	}
	refuse(w, status, "This cannot be stored: "+err.Error())
}

// publish serves both POST (a new item) and PUT (a new version of one).
func (a *API) publish(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok || !a.allowed(w, r, a.writes) {
		return
	}
	var req struct {
		Name, Author string
		Tags         []string
		Doc          json.RawMessage
		Declare      bool
		Private      bool
	}
	if !readBody(w, r, &req) {
		return
	}
	it := Item{Name: clean(req.Name, maxName), Author: clean(req.Author, maxAuthor), Tags: cleanTags(req.Tags), Private: req.Private}
	if it.Name == "" {
		refuse(w, http.StatusBadRequest, "It needs a name")
		return
	}
	kind, summary, doc, err := checkDocument(req.Doc, req.Private)
	if err != nil {
		refuseDocument(w, err)
		return
	}
	it.Kind, it.Summary = kind, summary
	if req.Declare {
		if err := a.store.Declare(account); err != nil {
			fail(w, err)
			return
		}
	}
	if it, err = a.store.Publish(account, r.PathValue("id"), it, doc); err != nil {
		fail(w, err)
		return
	}
	status := http.StatusCreated
	if r.Method == http.MethodPut {
		status = http.StatusOK
	}
	reply(w, status, it)
}

func (a *API) remove(w http.ResponseWriter, r *http.Request) {
	account, ok := a.account(w, r, true)
	if !ok {
		return
	}
	if err := a.store.Delete(account, r.PathValue("id")); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// clientKey tells clients apart for the limits; it is never stored. Behind
// our own proxy the address is the last one the proxy put in the header.
func clientKey(r *http.Request) string {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	addr, err := netip.ParseAddr(host)
	if err != nil {
		return host
	}
	if addr = addr.Unmap(); addr.IsPrivate() || addr.IsLoopback() {
		via := strings.Split(r.Header.Get("X-Forwarded-For"), ",")
		if real, err := netip.ParseAddr(strings.TrimSpace(via[len(via)-1])); err == nil {
			addr = real.Unmap()
		}
	}
	if addr.Is6() { // one household has a whole /64
		if p, err := addr.WithZone("").Prefix(64); err == nil {
			return p.String()
		}
	}
	return addr.String()
}

// limiter allows each key `burst` calls, which grow back over `per`.
type limiter struct {
	mu    sync.Mutex
	burst float64
	per   time.Duration
	now   func() time.Time
	left  map[string]allowance
}

type allowance struct {
	calls float64
	at    time.Time
}

func newLimiter(burst int, per time.Duration) *limiter {
	return &limiter{burst: float64(burst), per: per, now: time.Now, left: map[string]allowance{}}
}

func (l *limiter) allow(key string) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	if len(l.left) > 10_000 {
		for k, v := range l.left {
			if now.Sub(v.at) > l.per { // full again
				delete(l.left, k)
			}
		}
	}
	a, ok := l.left[key]
	if !ok {
		a = allowance{calls: l.burst, at: now}
	}
	a.calls = min(l.burst, a.calls+l.burst*float64(now.Sub(a.at))/float64(l.per))
	a.at = now
	allowed := a.calls >= 1
	if allowed {
		a.calls--
	}
	l.left[key] = a
	return allowed
}
