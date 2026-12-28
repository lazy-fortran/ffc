! Names of intrinsic procedures and arguments in uncommon places
module own_names
  implicit none
  private aint, anint                                ! the second one is the intrinsic procedure
  real, parameter :: aint = 2.5
  public :: twice
  type :: action
    integer :: factor
    procedure(twice), pointer, nopass :: run
  end type action
  type(action) :: doubled = action(2, twice)
contains
  integer function twice(k)
    integer, intent(in) :: k
    twice = 2*k
  end function twice
  real function half()
    half = aint/2
  end function half
  integer function done(k)
    integer, intent(in) :: k
    done = doubled%factor*doubled%run(k)
  end function done
end module own_names
program names_of_procedures
  use own_names, only: half, done
  implicit none
  call real()
  call usual_name()
  if (abs(atan(y=1.0, x=1.0) - 0.7853982) > 1e-6) error stop 1
  if (abs(atan2(x=1.0, y=2.0) - atan(2.0)) > 1e-6) error stop 2
  if (abs(atan(x=2.0) - 1.1071487) > 1e-6) error stop 3
  if (any(abs(bessel_jn(n1=0, n2=1, x=1.0) - [0.7651977, 0.4400506]) > 1e-6)) error stop 4
  if (abs(bessel_jn(x=1.0, n=1) - 0.4400506) > 1e-6) error stop 5
  if (transfer([1.5, -2.0], (0.0, 0.0)) /= (1.5, -2.0)) error stop 6
  if (abs(half() - 1.25) > 1e-6) error stop 7
  if (done(5) /= 20) error stop 8
  call with_hints()
contains
  subroutine with_hints()                            ! as the interfaces of MPI are written
    interface
      subroutine first_byte(x, n, b)
        !GCC$ attributes no_arg_check :: x
        integer, intent(in) :: x
        integer, intent(in) :: n
        integer(1), intent(out) :: b
      end subroutine first_byte
      subroutine sum_up(x, n, s)
        real, intent(inout) :: x(*)
        !DIR$ ignore_tkr (tkr) x
        integer, intent(in) :: n
        integer, intent(out) :: s
      end subroutine sum_up
    end interface
    integer(1) :: b
    integer :: a(6) = [1, 2, 3, 4, 5, 6], s
    call first_byte('A', 1, b)
    if (b /= 65) error stop 11
    call first_byte(a(3:), 1, b)
    if (b /= 3) error stop 12
    call first_byte(5_8, 1, b)
    if (b /= 5) error stop 13
    call sum_up(a(::2), 3, s)                        ! a copy that goes back
    if (s /= 9 .or. any(a /= [2, 2, 4, 4, 6, 6])) error stop 14
    call unchecked(7.0, 0)
    call unchecked([1, 2], 1)
  end subroutine with_hints
  subroutine unchecked(x, way)
    integer, intent(in) :: x, way
    !DEC$ attributes no_arg_check :: x
    if (way == 0 .and. transfer(x, 0.0) /= 7.0) error stop 21
    if (way == 1 .and. x /= 1) error stop 22
  end subroutine unchecked
end program names_of_procedures
subroutine real()
  print '(a)', 'own subroutine'
end subroutine real
subroutine usual_name()                              ! real_part is a variable here
  real_part = 3
  if (int(real_part) /= 3) error stop 31
end subroutine usual_name
real function real_part()
  real_part = 1
end function real_part
subroutine first_byte(x, n, b)
  integer(1), intent(in) :: x(*)
  integer, intent(in) :: n
  integer(1), intent(out) :: b
  b = x(n)
end subroutine first_byte
subroutine sum_up(x, n, s)
  integer, intent(inout) :: x(*)
  integer, intent(in) :: n
  integer, intent(out) :: s
  s = sum(x(:n))
  x(:n) = x(:n) + 1
end subroutine sum_up
