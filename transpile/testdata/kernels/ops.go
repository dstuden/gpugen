package kernels

//gpu:kernel
func Arith(id uint32, a float32, x []float32, y []float32) {
	y[id] = -(a*x[id] - 1.5) / 2
	y[id] += x[id]
	y[id] -= 1
	y[id] *= +a
	y[id] /= 3
}

//gpu:kernel
func Bits(id uint32, n int32, x []uint32, y []int32) {
	v := x[id]
	v = v>>8&0xFF | ^v
	v &^= 0xF0
	v <<= 2
	v >>= uint32(n)
	v ^= v << n
	v %= 7
	v &= 0xFFFF
	v |= 1
	x[id] = -v
	y[id] = -y[id]%5&^int32(id) - -2147483648
	y[id]++
	y[id]--
}

//gpu:kernel
func Logic(id uint32, x []float32, out []uint32) {
	ok := x[id] > 0 && x[id] < 1 || !(x[id] == 2)
	if ok != (x[id] >= 3) {
		out[id] = 1
	}
}

//gpu:kernel
func Convert(id uint32, x []uint32, y []float32, z []int32) {
	n := len(x)
	i := int32(id) - int32(n)
	y[id] = float32(x[id]) + float32(min(x[id], 255, uint32(len(y)))) + float32(max(i, -1))
	z[id] = int32(y[id]) + int32(len(z))
}
