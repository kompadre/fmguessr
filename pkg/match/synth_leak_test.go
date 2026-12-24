//go:build linux

package match

import (
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/kompadre/fmguessr/external/msfa"
)

// Every render creates a synth, so a match goes through thousands of them.
func TestSynthFreeReturnsMemory(t *testing.T) {
	resident := func() int {
		data, err := os.ReadFile("/proc/self/statm")
		if err != nil {
			t.Skip(err)
		}
		pages, err := strconv.Atoi(strings.Fields(string(data))[1])
		if err != nil {
			t.Fatal(err)
		}
		return pages * os.Getpagesize() >> 20
	}
	churn := func(n int) {
		for i := 0; i < n; i++ {
			msfa.NewSynth(RenderSampleRate).Free()
		}
	}
	churn(100)
	before := resident()
	churn(5000)
	if grown := resident() - before; grown > 30 {
		t.Errorf("5000 synths left %d MB behind", grown)
	}
}
