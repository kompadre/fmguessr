// Package exports keeps the folder of generated files, which anyone can make
// the server write to, from filling the disk.
package exports

import (
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
)

var ErrFull = errors.New("no room for more files, try again later")

// Only what the server made is ever removed.
var ours = regexp.MustCompile(`^(job|play|morph|export)_[0-9_]+$`)

// Somebody may be about to load what is younger.
const fresh = time.Minute

// Folder holds one directory for each thing that was made.
type Folder struct {
	mu    sync.Mutex
	dir   string
	limit int64
	used  int64
	made  map[string]entry
	now   func() time.Time
}

type entry struct {
	size int64
	at   time.Time
	busy bool // still being written
}

// Open uses dir, with what is in it already. A limit of 0 is none.
func Open(dir string, limit int64) (*Folder, error) {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, fmt.Errorf("create export directory: %w", err)
	}
	found, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read export directory: %w", err)
	}
	f := &Folder{dir: dir, limit: limit, made: map[string]entry{}, now: time.Now}
	for _, d := range found {
		info, err := d.Info()
		if err != nil || !d.IsDir() || !ours.MatchString(d.Name()) {
			continue
		}
		e := entry{size: size(filepath.Join(dir, d.Name())), at: info.ModTime()}
		f.made[d.Name()] = e
		f.used += e.size
	}
	return f, nil
}

// Make creates the directory name and returns its path. If the folder is full
// the oldest go; a match only goes for another match. Call Done when everything is written.
func (f *Folder) Make(name string) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.limit > 0 && f.used >= f.limit {
		f.makeRoom(isMatch(name))
		if f.used >= f.limit {
			return "", ErrFull
		}
	}
	path := filepath.Join(f.dir, name)
	if err := os.MkdirAll(path, 0755); err != nil {
		return "", fmt.Errorf("create export directory: %w", err)
	}
	e := f.made[name]
	e.busy, e.at = true, f.now()
	f.made[name] = e
	return path, nil
}

// Done counts what was written to the directory name.
func (f *Folder) Done(name string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	e, ok := f.made[name]
	if !ok {
		return
	}
	now := entry{size: size(filepath.Join(f.dir, name)), at: f.now()}
	f.used += now.size - e.size
	f.made[name] = now
}

// Tidy removes what is older than age.
func (f *Folder) Tidy(age time.Duration) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for name, e := range f.made {
		if !e.busy && f.now().Sub(e.at) > age {
			f.remove(name)
		}
	}
}

func isMatch(name string) bool { return strings.HasPrefix(name, "job_") }

// makeRoom frees a tenth of the limit, so that it is not needed every time.
func (f *Folder) makeRoom(forMatch bool) {
	var names []string
	for name, e := range f.made {
		if !e.busy && f.now().Sub(e.at) > fresh && (forMatch || !isMatch(name)) {
			names = append(names, name)
		}
	}
	slices.SortFunc(names, func(a, b string) int {
		if isMatch(a) != isMatch(b) {
			if isMatch(a) {
				return 1
			}
			return -1
		}
		return f.made[a].at.Compare(f.made[b].at)
	})
	for _, name := range names {
		if f.used <= f.limit-f.limit/10 {
			return
		}
		f.remove(name)
	}
}

func (f *Folder) remove(name string) {
	if err := os.RemoveAll(filepath.Join(f.dir, name)); err != nil {
		log.Printf("exports: %v", err)
		return // still counts, and is tried again
	}
	f.used -= f.made[name].size
	delete(f.made, name)
}

func size(dir string) (sum int64) {
	_ = filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil // gone meanwhile
		}
		if info, err := d.Info(); err == nil && !d.IsDir() {
			sum += info.Size()
		}
		return nil
	})
	return sum
}
