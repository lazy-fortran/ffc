! Specific intrinsic functions as arguments, targets and interfaces
elemental integer function rounded(a)
  real, intent(in) :: a
  rounded = int(a) + 1
end function
program p
  implicit none
  intrinsic :: nint, dsin, len, cabs, ccos, amod, index
  procedure(nint) :: rounded
  print *, rounded(1.5), rounded([1.5, 2.5])
  call show(dsin, 0.5d0)
  call text(len, index)
  call complex_numbers(cabs, ccos)
  call two(amod)
contains
  subroutine show(f, x)
    double precision, external :: f
    double precision :: x
    print '(f8.5)', f(x)
  end subroutine
  subroutine text(f, g)
    integer, external :: f, g
    print *, f('abcd'), g('abcd', 'cd')
  end subroutine
  subroutine complex_numbers(f, g)
    real, external :: f
    complex, external :: g
    print '(3f8.4)', f((3.0, 4.0)), g((0.5, 0.25))
  end subroutine
  subroutine two(f)
    real, external :: f
    print '(f8.4)', f(7.5, 2.0)
  end subroutine
end program
