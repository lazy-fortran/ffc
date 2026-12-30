/* Descriptors of Fortran objects for C, clause 18.5 of Fortran 2023. The numbers are those of gfortran, so object files of both agree.
   ffc uses this file if the C compiler has none of its own. */
#ifndef ISO_FORTRAN_BINDING_H
#define ISO_FORTRAN_BINDING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CFI_VERSION 1
#define CFI_MAX_RANK 15

typedef ptrdiff_t CFI_index_t;
typedef int8_t CFI_rank_t, CFI_attribute_t;
typedef int16_t CFI_type_t;

typedef struct CFI_dim_t { CFI_index_t lower_bound, extent, sm; } CFI_dim_t;

#define CFI_MEMBERS_ void *base_addr; size_t elem_len; int version; CFI_rank_t rank; CFI_attribute_t attribute; CFI_type_t type;
typedef struct CFI_cdesc_t { CFI_MEMBERS_ CFI_dim_t dim[]; } CFI_cdesc_t;
#define CFI_CDESC_T(r) struct { CFI_MEMBERS_ CFI_dim_t dim[r]; }

#define CFI_attribute_pointer 0
#define CFI_attribute_allocatable 1
#define CFI_attribute_other 2

#define CFI_SUCCESS 0
#define CFI_ERROR_BASE_ADDR_NULL 2
#define CFI_ERROR_BASE_ADDR_NOT_NULL 3
#define CFI_INVALID_ELEM_LEN 4
#define CFI_INVALID_RANK 5
#define CFI_INVALID_TYPE 6
#define CFI_INVALID_ATTRIBUTE 7
#define CFI_INVALID_EXTENT 8
#define CFI_INVALID_DESCRIPTOR 10
#define CFI_ERROR_MEM_ALLOCATION 11
#define CFI_ERROR_OUT_OF_BOUNDS 12

/* The type stands in the low byte, its kind above it */
#define CFI_type_mask 0xFF
#define CFI_type_kind_shift 8
#define CFI_type_Integer 1
#define CFI_type_Logical 2
#define CFI_type_Real 3
#define CFI_type_Complex 4
#define CFI_type_Character 5
#define CFI_type_of_(type, bytes) ((type) + ((int)(bytes) << 8))
#define CFI_type_fixed_(type, bytes) ((type) + ((bytes) << 8)) /* for #if */
#define CFI_type_signed_char CFI_type_of_(1, sizeof(signed char))
#define CFI_type_short CFI_type_of_(1, sizeof(short))
#define CFI_type_int CFI_type_of_(1, sizeof(int))
#define CFI_type_long CFI_type_of_(1, sizeof(long))
#define CFI_type_long_long CFI_type_of_(1, sizeof(long long))
#define CFI_type_size_t CFI_type_of_(1, sizeof(size_t))
#define CFI_type_int8_t CFI_type_of_(1, sizeof(int8_t))
#define CFI_type_int16_t CFI_type_of_(1, sizeof(int16_t))
#define CFI_type_int32_t CFI_type_of_(1, sizeof(int32_t))
#define CFI_type_int64_t CFI_type_of_(1, sizeof(int64_t))
#define CFI_type_int_least8_t CFI_type_of_(1, sizeof(int_least8_t))
#define CFI_type_int_least16_t CFI_type_of_(1, sizeof(int_least16_t))
#define CFI_type_int_least32_t CFI_type_of_(1, sizeof(int_least32_t))
#define CFI_type_int_least64_t CFI_type_of_(1, sizeof(int_least64_t))
#define CFI_type_int_fast8_t CFI_type_of_(1, sizeof(int_fast8_t))
#define CFI_type_int_fast16_t CFI_type_of_(1, sizeof(int_fast16_t))
#define CFI_type_int_fast32_t CFI_type_of_(1, sizeof(int_fast32_t))
#define CFI_type_int_fast64_t CFI_type_of_(1, sizeof(int_fast64_t))
#define CFI_type_intmax_t CFI_type_of_(1, sizeof(intmax_t))
#define CFI_type_intptr_t CFI_type_of_(1, sizeof(intptr_t))
#define CFI_type_ptrdiff_t CFI_type_of_(1, sizeof(ptrdiff_t))
#define CFI_type_int128_t CFI_type_fixed_(1, 16)
#define CFI_type_int_least128_t CFI_type_int128_t
#define CFI_type_int_fast128_t CFI_type_int128_t
#define CFI_type_Bool CFI_type_fixed_(2, 1)
#define CFI_type_float CFI_type_of_(3, sizeof(float))
#define CFI_type_double CFI_type_of_(3, sizeof(double))
#define CFI_type_float_Complex CFI_type_of_(4, sizeof(float))
#define CFI_type_double_Complex CFI_type_of_(4, sizeof(double))
#if defined(__LDBL_MANT_DIG__) && __LDBL_MANT_DIG__ == 64
#define CFI_type_long_double CFI_type_fixed_(3, 10)
#define CFI_type_long_double_Complex CFI_type_fixed_(4, 10)
#else
#define CFI_type_long_double CFI_type_of_(3, sizeof(long double))
#define CFI_type_long_double_Complex CFI_type_of_(4, sizeof(long double))
#endif
#ifdef __FLT128_MANT_DIG__
#define CFI_type_float128 CFI_type_fixed_(3, 16)
#define CFI_type_float128_Complex CFI_type_fixed_(4, 16)
#else /* C has no such type */
#define CFI_type_float128 (-2)
#define CFI_type_float128_Complex (-2)
#endif
#define CFI_type_char CFI_type_fixed_(5, 1)
#define CFI_type_ucs4_char CFI_type_fixed_(5, 4)
#define CFI_type_struct 6
#define CFI_type_cptr 7
#define CFI_type_cfunptr 8
#define CFI_type_other (-1)

void *CFI_address(const CFI_cdesc_t *, const CFI_index_t []);
int CFI_allocate(CFI_cdesc_t *, const CFI_index_t [], const CFI_index_t [], size_t);
int CFI_deallocate(CFI_cdesc_t *);
int CFI_establish(CFI_cdesc_t *, void *, CFI_attribute_t, CFI_type_t, size_t, CFI_rank_t, const CFI_index_t []);
int CFI_is_contiguous(const CFI_cdesc_t *);
int CFI_section(CFI_cdesc_t *, const CFI_cdesc_t *, const CFI_index_t [], const CFI_index_t [], const CFI_index_t []);
int CFI_select_part(CFI_cdesc_t *, const CFI_cdesc_t *, size_t, size_t);
int CFI_setpointer(CFI_cdesc_t *, CFI_cdesc_t *, const CFI_index_t []);

#ifdef __cplusplus
}
#endif

#endif
