package main

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"maps"
	"math/rand/v2"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/dstuden/gpugen/gpu"
)

type blurFunc func(w, h uint32, weights []float32, src, dst []uint32) error

var runners = map[string]blurFunc{
	"parallel-cpu": blurParallel,
	"gpu":          blurGPU,
}

func blurParallel(w, h uint32, weights []float32, src, dst []uint32) error {
	n := int(w * h)
	order := rand.Perm(n)
	workers := min(runtime.GOMAXPROCS(0), n)
	var wg sync.WaitGroup
	for i := range workers {
		chunk := order[i*n/workers : (i+1)*n/workers]
		wg.Go(func() {
			for _, id := range chunk {
				GaussianBlur(uint32(id), w, h, weights, src, dst)
			}
		})
	}
	wg.Wait()
	return nil
}

type testImage struct {
	name string
	img  *image.RGBA
}

func testImages(t *testing.T) []testImage {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 2))
	noise := func(w, h int) *image.RGBA {
		img := image.NewRGBA(image.Rect(0, 0, w, h))
		p := pixels(img)
		for i := range p {
			p[i] = rng.Uint32()
		}
		return img
	}
	imgs := []testImage{
		{"noise-1x1", noise(1, 1)},
		{"noise-1x50", noise(1, 50)},
		{"noise-50x1", noise(50, 1)},
		{"noise-37x23", noise(37, 23)},
		{"noise-129x65", noise(129, 65)},
		{"pattern-256x256", testPattern(256, 256)},
	}
	files, _ := filepath.Glob(filepath.Join("testdata", "*"))
	for _, f := range files {
		img, err := loadImage(f)
		if err != nil {
			t.Fatal(err)
		}
		imgs = append(imgs, testImage{filepath.Base(f), img})
	}
	return imgs
}

func TestRunnersMatchCPU(t *testing.T) {
	names := slices.Sorted(maps.Keys(runners))
	for _, ti := range testImages(t) {
		w, h := uint32(ti.img.Rect.Dx()), uint32(ti.img.Rect.Dy())
		src := pixels(ti.img)
		for _, sigma := range []float64{0, 1, 2} {
			weights := gaussianWeights(sigma)
			want := make([]uint32, len(src))
			blurCPU(w, h, weights, src, want)

			for _, name := range names {
				t.Run(fmt.Sprintf("%s/%s/sigma%g", name, ti.name, sigma), func(t *testing.T) {
					in := slices.Clone(src)
					got := make([]uint32, len(in))
					err := runners[name](w, h, weights, in, got)
					if errors.Is(err, gpu.ErrNoDevice) {
						t.Skip(err)
					}
					if err != nil {
						t.Fatal(err)
					}
					comparePixels(t, int(w), got, want, 1)
					if !slices.Equal(in, src) {
						t.Error("runner modified the input image")
					}
				})
			}
		}
	}
}

func comparePixels(t *testing.T, w int, got, want []uint32, tol int) {
	t.Helper()
	diff := image.NewGray(image.Rect(0, 0, w, len(want)/w))
	bad, worst := 0, 0
	for i := range want {
		d := channelDiff(got[i], want[i])
		if d <= tol {
			continue
		}
		bad++
		worst = max(worst, d)
		diff.SetGray(i%w, i/w, color.Gray{Y: 255})
		if bad <= 5 {
			t.Errorf("pixel (%d,%d): got %08x, want %08x", i%w, i/w, got[i], want[i])
		}
	}
	if bad == 0 {
		return
	}
	t.Errorf("%d of %d pixels differ by more than %d (worst %d)", bad, len(want), tol, worst)
	path := filepath.Join(t.ArtifactDir(), "diff.png")
	if err := savePNG(path, diff); err == nil {
		t.Logf("diff image: %s (kept with go test -artifacts)", path)
	}
}

func channelDiff(a, b uint32) int {
	d := 0
	for shift := 0; shift < 32; shift += 8 {
		ca, cb := int(a>>shift&0xFF), int(b>>shift&0xFF)
		d = max(d, ca-cb, cb-ca)
	}
	return d
}
