package exports

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestFolder(t *testing.T) {
	dir := t.TempDir()
	now := time.Now()
	write := func(path string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(path, "a.wav"), make([]byte, 100), 0644); err != nil {
			t.Fatal(err)
		}
	}
	has := func(name string) bool {
		_, err := os.Stat(filepath.Join(dir, name))
		return err == nil
	}
	// From before a restart, and somebody else's.
	for name, age := range map[string]time.Duration{"job_1_1": 2 * time.Hour, "job_2_2": 10 * time.Minute, "sessions": 9 * time.Hour, "job_mine": 9 * time.Hour} {
		path := filepath.Join(dir, name)
		os.Mkdir(path, 0755)
		write(path)
		os.Chtimes(path, now.Add(-age), now.Add(-age))
	}
	f, err := Open(dir, 500)
	if err != nil {
		t.Fatal(err)
	}
	f.now = func() time.Time { return now }
	f.Tidy(time.Hour)
	if has("job_1_1") || !has("job_2_2") || !has("sessions") || !has("job_mine") || f.used != 100 {
		t.Fatalf("after a restart: %v, %d used", f.made, f.used)
	}

	add := func(name string) error {
		path, err := f.Make(name)
		if err != nil {
			return err
		}
		write(path)
		f.Done(name)
		return nil
	}
	for _, name := range []string{"play_1", "play_2", "play_3", "play_4"} {
		if err := add(name); err != nil {
			t.Fatal(err)
		}
		now = now.Add(time.Second)
	}
	// Full of what was made just now: nobody loses anything.
	if err := add("play_5"); !errors.Is(err, ErrFull) || !has("play_1") || has("play_5") {
		t.Errorf("full: %v", err)
	}
	// Later the oldest goes, but not an older match.
	now = now.Add(2 * time.Minute)
	if err := add("play_5"); err != nil || has("play_1") || !has("play_2") || !has("job_2_2") || f.used != 500 {
		t.Errorf("making room: %v, %v", err, f.made)
	}
	// Matches go for another match only, after all else.
	now = now.Add(2 * time.Minute)
	f.limit = 100
	if err := add("play_6"); !errors.Is(err, ErrFull) || !has("job_2_2") || has("play_5") {
		t.Errorf("a match in the way: %v, %v", err, f.made)
	}
	if err := add("job_3_3"); err != nil || has("job_2_2") {
		t.Errorf("another match: %v, %v", err, f.made)
	}
	f.limit = 500
	// What is being written stays.
	path, err := f.Make("morph_1")
	if err != nil {
		t.Fatal(err)
	}
	now = now.Add(3 * time.Hour)
	f.Tidy(time.Hour)
	write(path)
	f.Done("morph_1")
	if len(f.made) != 1 || !has("morph_1") || f.used != 100 {
		t.Errorf("while writing: %v, %d used", f.made, f.used)
	}
}
