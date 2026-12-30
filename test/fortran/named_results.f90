!$fo language(gnu)
! Submodules with procedures of the same name, results that are procedure pointers by an interface body, specific functions of
! intrinsic procedures as arguments
module shapes
  implicit none
  interface
    module subroutine first(r)
      integer, intent(out) :: r
    end subroutine first
    module subroutine second(r)
      integer, intent(out) :: r
    end subroutine second
  end interface
contains
  integer function twice(x)
    integer, intent(in) :: x
    twice = 2*x
  end function twice
  function pointer_first()
    pointer :: pointer_first
    interface
      integer function pointer_first(x)
        integer, intent(in) :: x
      end function pointer_first
    end interface
    pointer_first => twice
  end function pointer_first
  function pointer_last()
    interface
      integer function pointer_last(x)
        integer, intent(in) :: x
      end function pointer_last
    end interface
    pointer :: pointer_last
    pointer_last => twice
  end function pointer_last
end module shapes

submodule (shapes) sub_a
  implicit none
  interface
    module subroutine value(r)
      integer, intent(out) :: r
    end subroutine value
  end interface
contains
  module subroutine first(r)
    integer, intent(out) :: r
    call value(r)
  end subroutine first
end submodule sub_a

submodule (shapes) sub_b
  implicit none
  interface
    module subroutine value(r)
      integer, intent(out) :: r
    end subroutine value
  end interface
contains
  module subroutine second(r)
    integer, intent(out) :: r
    call value(r)
  end subroutine second
end submodule sub_b

submodule (shapes:sub_a) in_a
contains
  module procedure value
    r = 10
  end procedure value
end submodule in_a

submodule (shapes:sub_b) in_b
contains
  module procedure value
    r = 20
  end procedure value
end submodule in_b

program named_results
  use shapes
  implicit none
  intrinsic :: acosh, dasinh, atanh, zabs, zsqrt, dimag
  procedure(integer), pointer :: p
  integer :: a, b
  call first(a)
  call second(b)
  print *, a, b
  p => pointer_first()
  print *, p(4)
  p => pointer_last()
  print *, p(6)
  call show(acosh, 1.5)
  call show(atanh, 0.5)
  call show_double(dasinh, 0.5d0)
  call show_complex(zabs, (3.0d0, 4.0d0))
  call show_complex(dimag, (3.0d0, 4.0d0))
  call show_specifics()
contains
  subroutine show_specifics()                          ! the type of the argument chooses the specific function
    intrinsic :: alog, dlog, dabs, iabs
    interface ln
      procedure :: alog, dlog
    end interface ln
    interface mag
      procedure :: dabs, iabs
    end interface mag
    print '(2f20.16)', ln(2.0), ln(2.0d0)
    print '(i4, f8.4, 3i4)', mag(-3), mag(-2.5d0), mag([-1, 2, -3])
  end subroutine show_specifics
  subroutine show(f, x)
    real, external :: f
    real, intent(in) :: x
    print '(f8.5)', f(x)
  end subroutine show
  subroutine show_double(f, x)
    real(kind=8), external :: f
    real(kind=8), intent(in) :: x
    print '(f8.5)', f(x)
  end subroutine show_double
  subroutine show_complex(f, z)
    real(kind=8), external :: f
    complex(kind=8), intent(in) :: z
    print '(f8.5)', f(z)
  end subroutine show_complex
end program named_results
