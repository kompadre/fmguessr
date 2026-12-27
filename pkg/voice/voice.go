// Package voice says when two DX7 voices are the same sound.
package voice

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"strings"
)

// Size is what a voice takes in a bank.
const Size = 128

const (
	operators    = 6
	operatorSize = 17
	transpose    = 117
	name         = 118 // to the end
)

// used has the bits of a byte that mean something, where that is not all
// seven.
var used = func() (bits [Size]byte) {
	for i := range bits {
		bits[i] = 0x7F
	}
	for op := range operators {
		bits[op*operatorSize+11] = 0x0F // curves
		bits[op*operatorSize+13] = 0x1F // velocity and amplitude modulation
		bits[op*operatorSize+15] = 0x3F // coarse frequency and mode
	}
	bits[110] = 0x1F // algorithm
	bits[111] = 0x0F // feedback and key sync
	return bits
}()

// Plain returns the voice without the bits that mean nothing. The codebook
// sets some of them (match.NudgeVoiceBytes), and the top one must not be sent
// to a DX7.
func Plain(data [Size]byte) [Size]byte {
	for i := range data {
		data[i] &= used[i]
	}
	return data
}

// Key is the same for voices with the same settings, whatever their name. The
// transpose does not count either: the codebook resets it.
func Key(data [Size]byte) string {
	data = Plain(data)
	data[transpose] = 0
	sum := sha256.Sum256(data[:name])
	return hex.EncodeToString(sum[:8])
}

// Decode reads a voice in base64 the way a browser does: spaces do not
// matter, nor does the padding.
func Decode(text string) (data [Size]byte, ok bool) {
	const most = 1 << 10 // far more than a voice takes
	if len(text) < base64.RawStdEncoding.EncodedLen(Size) || len(text) > most {
		return data, false
	}
	text = strings.TrimRight(strings.Join(strings.Fields(text), ""), "=")
	raw, err := base64.RawStdEncoding.DecodeString(text)
	if err != nil || len(raw) != Size {
		return data, false
	}
	return [Size]byte(raw), true
}
