! -fallow-invalid-boz: such constants can stand where a number can, and their letter behind them. A format goes on behind a comment
program loose_constants
  use, intrinsic :: iso_c_binding, only: f_c_string, c_null_char
  implicit none
  integer :: i, j
  complex :: z
  character(len=6) :: s
  data i, j /z'ab', 'ab'x/
  z = complex(z'4444', 42)
  print *, i, j, z, complex(z'44444400', 42.0), float(b'101')
  print *, o'17'
  print 100
100 format('one'&! comment
        ,' two' & ! another one
      )
  s = 'ab  '
  print *, len(f_c_string(s)), len(f_c_string(s, .true.)), f_c_string(s) == 'ab'//c_null_char
  print *, dcosd(60d0), datan2d(1d0, 1d0), lnblnk(s)
end program loose_constants
