# Builds libeloc.so for ../sampling_cuda.py. No GPU needed to compile.
# sm_89 matches the project's GPUs; change -arch for other hardware.
libeloc.so: eloc_python.cu eloc_batched.cu eloc_batched.h cuda_utils.h
	nvcc -O3 -arch=sm_80 -shared -Xcompiler -fPIC -I. -o $@ eloc_python.cu eloc_batched.cu
