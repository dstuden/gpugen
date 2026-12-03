package main

import (
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"log"
	"os"
	"sync"
	"time"
	"unsafe"

	"github.com/dstuden/gpugen/gpu"
)

func main() {
	in := flag.String("in", "", "input PNG or JPEG (default: test pattern)")
	out := flag.String("out", "blurred.png", "output PNG")
	sigma := flag.Float64("sigma", 3, "Gaussian standard deviation in pixels")
	cpu := flag.Bool("cpu", false, "run on the CPU instead of the GPU")
	flag.Parse()

	if err := run(*in, *out, *sigma, *cpu); err != nil {
		log.Fatal(err)
	}
}

func run(in, out string, sigma float64, onCPU bool) error {
	if sigma < 0 {
		return errors.New("sigma must be >= 0")
	}

	var setup sync.WaitGroup
	var setupErr error
	var setupTime time.Duration
	if !onCPU {
		setup.Go(func() {
			start := time.Now()
			setupErr = gpu.Init()
			setupTime = time.Since(start)
		})
	}

	src := testPattern(512, 512)
	if in != "" {
		var err error
		if src, err = loadImage(in); err != nil {
			return err
		}
	}
	dst := image.NewRGBA(src.Rect)
	w, h := uint32(src.Rect.Dx()), uint32(src.Rect.Dy())

	blur, device := blurGPU, "GPU"
	if onCPU {
		blur, device = blurCPU, "CPU"
	} else {
		setup.Wait()
		if setupErr != nil {
			return setupErr
		}
		fmt.Printf("GPU setup took %v\n", setupTime)
	}
	start := time.Now()
	if err := blur(w, h, gaussianWeights(sigma), pixels(src), pixels(dst)); err != nil {
		return err
	}
	fmt.Printf("blurred %dx%d with sigma %g on the %s in %v\n", w, h, sigma, device, time.Since(start))
	return savePNG(out, dst)
}

func blurCPU(w, h uint32, weights []float32, src, dst []uint32) error {
	for id := range w * h {
		GaussianBlur(id, w, h, weights, src, dst)
	}
	return nil
}

func blurGPU(w, h uint32, weights []float32, src, dst []uint32) error {
	return RunGaussianBlur(int(w*h), w, h, weights, src, dst)
}

func loadImage(path string) (*image.RGBA, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", path, err)
	}
	b := img.Bounds()
	if b.Empty() {
		return nil, fmt.Errorf("%s is empty", path)
	}
	rgba := image.NewRGBA(image.Rect(0, 0, b.Dx(), b.Dy()))
	draw.Draw(rgba, rgba.Rect, img, b.Min, draw.Src)
	return rgba, nil
}

func savePNG(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func pixels(img *image.RGBA) []uint32 {
	return unsafe.Slice((*uint32)(unsafe.Pointer(unsafe.SliceData(img.Pix))), len(img.Pix)/4)
}

func testPattern(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	colors := []color.RGBA{
		{230, 57, 70, 255}, {241, 250, 238, 255},
		{69, 123, 157, 255}, {29, 53, 87, 255},
	}
	for y := range h {
		for x := range w {
			c := colors[(x/32+y/32*2)%len(colors)]
			if (x+y)%64 < 2 {
				c = color.RGBA{A: 255}
			}
			img.SetRGBA(x, y, c)
		}
	}
	return img
}
