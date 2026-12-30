!$fo language(gnu)
! Texts of the compiler as constants, statement functions with texts, constructors of class values and
! of texts with several lengths, elements of class(*) by a vector
module compiled
  use, intrinsic :: iso_fortran_env, only: compiler_version, compiler_options
  implicit none
  character(len=*), parameter :: version = compiler_version()
  character(len=len(compiler_version())) :: same
  character(len=*), parameter :: both(2) = [compiler_options(), compiler_options()]
end module compiled

subroutine statement_functions(i)
  implicit none
  integer :: i, k
  character(len=1) :: letter
  character(len=6) :: wide
  character(len=2) :: narrow
  character(len=3) :: s
  letter(k) = achar(k + 96)
  wide(s, k) = s//achar(k + 96)
  narrow(k) = 'ab'//achar(k + 96)
  print *, letter(i), '|', wide('xyz', i), '|', narrow(i), '|', len(wide('xyz', 1)), wide('abc', 2)//letter(3)
end subroutine statement_functions

program constant_texts
  use compiled
  implicit none
  type :: point
    integer :: i = 0
  end type point
  type, extends(point) :: wide_point
    integer :: j = 1
  end type wide_point
  class(point), allocatable :: a(:), b(:), one, all(:)
  class(*), allocatable :: any(:)
  character(len=5) :: long = 'vwxyz'
  character(len=2) :: short = 'mn'
  integer :: i
  same = version
  print *, same == compiler_version(), len(version) == len(same), index(version, 'GCC') > 0, size(both)
  call statement_functions(4)
  allocate (wide_point :: a(2), b(3), one)
  a(:)%i = [1, 2]
  b(:)%i = [3, 4, 5]
  one%i = 6
  allocate (all, source=[a, b, one])
  print *, size(all), all%i, same_type_as(all, point())
  all = [b(3:1:-2), a]
  print *, size(all), all%i
  print *, [long, short, 'opqrstu'], '|', len([short, long]), [short, long], (len([long, short]), i=1, 2)
  allocate (any(4), source=[10, 20, 30, 40])
  call show(any([4, 1, 1]))
  any = any([3, 2])
  call show(any)
  if (size(both) == 0) call show_text("ab")           ! too short, of which gfortran only warns
contains
  subroutine show_text(text)
    character(len=5), intent(in) :: text
    print *, text
  end subroutine show_text
  subroutine show(x)
    class(*), intent(in) :: x(:)
    select type (x)
    type is (integer)
      print *, size(x), x
    end select
  end subroutine show
end program constant_texts
