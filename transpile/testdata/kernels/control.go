package kernels

const scale = 2

//gpu:kernel
func Loops(id uint32, n uint32, x []float32) {
	var sum float32
	for i := uint32(0); i < n; i++ {
		if i%2 == 0 {
			continue
		}
		sum += x[i]
	}
	j := int32(0)
	for j < 10 {
		j++
	}
	for {
		if j > 20 {
			break
		}
		j += scale
	}
	for k := range n {
		sum += float32(k)
	}
	for range 3 {
		sum *= 0.5
	}
	for k, v := range x {
		sum += v * float32(k)
	}
	for _, v := range x {
		sum -= v
	}
	x[id] = sum + float32(j)
}

//gpu:kernel
func Branches(id uint32, x []float32) {
	if v := x[id]; v < 0 {
		x[id] = 0
	} else if v > 1 {
		x[id] = 1
	} else if w := v * v; w > 0.5 {
		x[id] = w
	} else {
		{
			var a, b float32 = 1, 2
			x[id] = a + b
		}
		return
	}
	const half = 0.5
	var y = x[id] * half
	var z float32
	_ = z
	x[id] = y
}
