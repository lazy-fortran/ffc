! Prints what each rule of the old preprocessor gives. The expected output is that of gfortran
#define ONE 1
#define TWICE(x) ((x) + (x))
#define SHOW(x) print *, "x", ' x ', x
#define JOIN(a, b) a/**/b
#define PAIR(a, b) a, b
#define LATER TWICE
#define NOTHING()
#define LONG_SUM ONE + \
  2
#define HIDDEN 5 /* no part of it */
#/**/define/**/SPACED/* over
two lines */7
program main
  implicit none
  integer :: value1 = 3, n
  character(len=*), parameter :: text = 'ONE // TWICE(2)', other = "/* stays */"
#include "part.inc"
#define FILE_NAME "part.inc"
#include FILE_NAME
  print *, text, other, TWICE(TWICE(ONE)), LATER (4) NOTHING(), 1ONE, LONG_SUM, HIDDEN, SPACED
  SHOW(ONE)
  SHOW((/ONE, 2/))
  print *, JOIN(value,1), JOIN("a, (b", // ")c"), PAIR('it''s', ONE) ! don't stop at ONE /* or here
  print *, TWICE(ONE +
    2), __LINE__
  print *, __LINE__ /* a comment
    over lines */ , __LINE__, "joined \
ONE"
#if defined(ONE) && !defined TWO && TWICE(ONE) == 2 && 0x1F == 037 + 0
  n = 1
#elif 1/0
  n = 2
#else
  n = 3
#endif
#if 0 || (1 ? 2 : 1/0) != 2 || -1 > 0u && 1 << 62 < 0
  n = n + 10
#elif -1 > 0u && ~0 == -1 && (7 & 3 ^ 1 | 8) == 10 && 7 % 4 - 2 * 3 == -3 && 1 - 1 - 1 < 0 && UNKNOWN == 0
  n = n + 20
#endif
#ifdef GIVEN
  n = n + GIVEN
#endif
#undef ONE
#ifndef ONE
  n = n + 100
#endif
#if 0
#error not read, and neither is it's end
#if 1
  n = -1
#else
  n = -2
#endif
#endif
  print *, n, __FILE__(len(__FILE__) - 7:)
#line 70 "elsewhere.f90"
  print *, __LINE__, __FILE__
#ifdef __GFORTRAN__
  print *, 'end'
#endif
end program main
