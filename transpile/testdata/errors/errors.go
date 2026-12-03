package errs

type T struct{}

var global float32

func helper() float32 { return 1 }

//gpu:kernel
func (T) Method(id uint32) {}

//gpu:kernel
func Returns(id uint32) int { return 0 }

//gpu:kernel
func Generic[E any](id uint32) {}

//gpu:kernel
func Variadic(id uint32, x ...float32) {}

//gpu:kernel
func NoParams() {}

//gpu:kernel
func Unnamed(id uint32, _ []float32) {}

//gpu:kernel
func WrongID(id int32) {}

//gpu:kernel
func BadParams(id uint32, n int, f float64, b bool, bs []byte, m map[int]int, a [4]float32) {}

//gpu:kernel

func Detached(id uint32) {}

// gpu:kernel
func Spaced(id uint32) {}

//gpu:kernels
func Misspelled(id uint32) {}

//gpu:kernel
func Body(id uint32, x []float32) {
	f := func() {}
	f()
	_ = helper()
	x[id] = global
	d := 1.5
	_ = d
	s := x[1:]
	_ = s
	a, b := 1, 2
	_, _ = a, b
	go f()
	defer f()
	p := &x[0]
	_ = p
	var t T
	_ = t
	str := "hi"
	_ = str
	var i int
	for i = range 3 {
	}
	_ = i
	for k := range 4 {
		switch k {
		case 1:
			fallthrough
		case 2:
		}
	}
L:
	for {
		break L
	}
}
