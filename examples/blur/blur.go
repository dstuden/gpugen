package main

import "math"

//go:generate go run github.com/dstuden/gpugen/cmd/gpugen

//gpu:kernel
func GaussianBlur(id uint32, w, h uint32, weights []float32, src, dst []uint32) {
	radius := int32(len(weights)) / 2
	x := int32(id % w)
	y := int32(id / w)
	maxX := int32(w) - 1
	maxY := int32(h) - 1

	var r, g, b, a float32
	for dy := -radius; dy <= radius; dy++ {
		ny := min(max(y+dy, 0), maxY)
		wy := weights[dy+radius]
		for dx := -radius; dx <= radius; dx++ {
			nx := min(max(x+dx, 0), maxX)
			k := wy * weights[dx+radius]
			p := src[ny*int32(w)+nx]
			r += k * float32(p&0xFF)
			g += k * float32((p>>8)&0xFF)
			b += k * float32((p>>16)&0xFF)
			a += k * float32(p>>24)
		}
	}

	dst[id] = min(uint32(r+0.5), 255) |
		min(uint32(g+0.5), 255)<<8 |
		min(uint32(b+0.5), 255)<<16 |
		min(uint32(a+0.5), 255)<<24
}

func gaussianWeights(sigma float64) []float32 {
	if sigma <= 0 {
		return []float32{1}
	}
	radius := int(math.Ceil(3 * sigma))
	ws := make([]float64, 2*radius+1)
	sum := 0.0
	for i := range ws {
		x := float64(i - radius)
		ws[i] = math.Exp(-x * x / (2 * sigma * sigma))
		sum += ws[i]
	}
	out := make([]float32, len(ws))
	for i, w := range ws {
		out[i] = float32(w / sum)
	}
	return out
}
