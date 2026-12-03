package kernels

//gpu:kernel
func ScaleAdd(id uint32, a float32, x []float32, y []float32) {
	y[id] = a*x[id] + y[id]
}
