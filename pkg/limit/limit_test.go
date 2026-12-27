package limit

import (
	"fmt"
	"net/http/httptest"
	"testing"
	"time"
)

func TestClient(t *testing.T) {
	for _, c := range []struct{ remote, via, want string }{
		{"203.0.113.5:1", "", "203.0.113.5"},
		{"203.0.113.5:1", "1.2.3.4", "203.0.113.5"}, // not our proxy: not believed
		{"172.18.0.3:1", "1.2.3.4, 198.51.100.7", "198.51.100.7"},
		{"172.18.0.3:1", "nonsense", "172.18.0.3"},
		{"[2001:db8:1:2:3::4]:1", "", "2001:db8:1:2::/64"},
	} {
		r := httptest.NewRequest("GET", "/", nil)
		r.RemoteAddr = c.remote
		if c.via != "" {
			r.Header.Set("X-Forwarded-For", c.via)
		}
		if got := Client(r); got != c.want {
			t.Errorf("%s via %q: got %s, want %s", c.remote, c.via, got, c.want)
		}
	}
}

func TestLimiter(t *testing.T) {
	now := time.Unix(0, 0)
	l := New(2, time.Minute)
	l.now = func() time.Time { return now }
	got := []bool{l.Allow("a"), l.Allow("a"), l.Allow("a"), l.Allow("b")}
	now = now.Add(31 * time.Second)
	got = append(got, l.Allow("a"), l.Allow("a"))
	if want := "[true true false true true false]"; fmt.Sprint(got) != want {
		t.Errorf("got %v, want %s", got, want)
	}
}
