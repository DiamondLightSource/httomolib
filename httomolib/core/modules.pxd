cdef extern from "rescale_to_int.h":
    int rescale_float_to_int8(const float* Input, unsigned char* Output, float input_min, float input_max, float factor, size_t total_elements) noexcept nogil
    int rescale_float_to_int16(const float* Input, unsigned short* Output, float input_min, float input_max, float factor, size_t total_elements) noexcept nogil
    int rescale_float_to_int32(const float* Input, unsigned int* Output, float input_min, float input_max, float factor, size_t total_elements) noexcept nogil

cdef extern from "data_check.h":
    int count_zeros_16bit_data(const unsigned short* Input, size_t* Output, size_t total_elements) noexcept nogil
    int count_zeros_32bit_float_data(const float* Input, size_t* Output, size_t total_elements) noexcept nogil
    int check_nans_infs_32bit_float_data(float* Input, unsigned char* ifnaninfs_present, size_t total_elements) noexcept nogil