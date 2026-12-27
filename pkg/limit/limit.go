// Package limit keeps one visitor from using up what is meant for all.
package limit

import (
	"net"
	"net/http"
	"net/netip"
	"strings"
	"sync"
	"time"
)

// Client tells clients apart for the limits; it is never stored. Behind
// our own proxy the address is the last one the proxy put in the header.
func Client(r *http.Request) string {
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

// Limiter allows each key `burst` calls, which grow back over `per`.
type Limiter struct {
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

func New(burst int, per time.Duration) *Limiter {
	return &Limiter{burst: float64(burst), per: per, now: time.Now, left: map[string]allowance{}}
}

func (l *Limiter) Allow(key string) bool {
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
