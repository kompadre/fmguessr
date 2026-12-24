package match

import (
	"math"
	"math/bits"
	"sync"
)

// realFFT computes magnitude spectra of real frames of one power-of-two size. Scoring spends
// most of its time here, so unlike the general FFT library it packs the frame into a complex FFT
// of half the size and never allocates. It holds scratch space: not safe for concurrent use.
type realFFT struct {
	size   int
	rev    []int
	stages []complex128 // twiddles of all stages, back to back
	unpack []complex128 // exp(-2*pi*i*k/size)
	z      []complex128
}

var realFFTPools sync.Map // map[int]*sync.Pool

// getRealFFT borrows a transform for the given size (a power of two >= 4); return it with put.
func getRealFFT(size int) *realFFT {
	p, ok := realFFTPools.Load(size)
	if !ok {
		p, _ = realFFTPools.LoadOrStore(size, &sync.Pool{New: func() any { return newRealFFT(size) }})
	}
	return p.(*sync.Pool).Get().(*realFFT)
}

func (f *realFFT) put() {
	p, _ := realFFTPools.Load(f.size)
	p.(*sync.Pool).Put(f)
}

func newRealFFT(size int) *realFFT {
	half := size / 2
	f := &realFFT{size: size, rev: make([]int, half), unpack: make([]complex128, half), z: make([]complex128, half)}
	shift := 64 - uint(bits.TrailingZeros(uint(half)))
	for i := range f.rev {
		f.rev[i] = int(bits.Reverse64(uint64(i)) >> shift)
	}
	twiddle := func(k, n int) complex128 {
		sin, cos := math.Sincos(-2 * math.Pi * float64(k) / float64(n))
		return complex(cos, sin)
	}
	for h := 1; h < half; h *= 2 {
		for k := 0; k < h; k++ {
			f.stages = append(f.stages, twiddle(k, 2*h))
		}
	}
	for k := range f.unpack {
		f.unpack[k] = twiddle(k, size)
	}
	return f
}

// magnitudes writes |X[k]| for k = 0..size/2 into out. frame must hold size samples.
func (f *realFFT) magnitudes(frame, out []float64) {
	z, half := f.z, f.size/2
	for i, r := range f.rev {
		z[r] = complex(frame[2*i], frame[2*i+1])
	}
	tw := f.stages
	for h := 1; h < half; h *= 2 {
		w := tw[:h]
		tw = tw[h:]
		for s := 0; s < half; s += 2 * h {
			a, b := z[s:s+h], z[s+h:s+2*h]
			b = b[:len(a)]
			w := w[:len(a)]
			for k := range a {
				t := b[k] * w[k]
				b[k] = a[k] - t
				a[k] += t
			}
		}
	}
	// Separate the spectra of the even and odd samples and combine them.
	out[0] = math.Abs(real(z[0]) + imag(z[0]))
	out[half] = math.Abs(real(z[0]) - imag(z[0]))
	for k := 1; k < half; k++ {
		c := complex(real(z[half-k]), -imag(z[half-k]))
		even, odd := (z[k]+c)*0.5, (z[k]-c)*complex(0, -0.5)
		x := even + odd*f.unpack[k]
		out[k] = math.Sqrt(real(x)*real(x) + imag(x)*imag(x))
	}
}
