! Hollerith constants: their length is a multiple of 8, and arrays of numbers can be formats from any element on
program hollerith_texts
  implicit none
  character(*), parameter :: h = 6Habcdef, k = 4Habcd
  complex :: a(2, 2)
  real :: r(3)
  character(20) :: line
  data a /8H(i3),abc, 0, 4H(i4), 8H    (i9)/
  data r /4H    , 4H(i7,, 4H'x')/
  print *, len(h), len(k), h == 'abcdef'
  print '(3a)', '[', 5Hhello, ']'
  write (line, a) 3
  print *, line
  write (line, a(1, 2)) 4
  print *, line
  write (line, r(2)) 5
  print *, line
  call tell('abc')
  call tell(3Habc)
contains
  subroutine tell(x)                                 ! a Hollerith constant has no type for select type
    class(*), intent(in) :: x
    select type (x)
    type is (character(*))
      print *, 'text ', x
    class default
      print *, 'something else'
    end select
  end subroutine tell
end program hollerith_texts
