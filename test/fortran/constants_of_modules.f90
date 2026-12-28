! Constants of intrinsic modules in arrays, texts and as arrays, and addresses of parts of arrays
program p
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: integer_kinds, character_kinds, real_kinds
  implicit none
  integer :: a(2), i
  integer, parameter :: rk(size(real_kinds)) = real_kinds
  character(kind=c_char) :: c(3)
  character(len=:), allocatable :: b
  integer, target :: numbers(6) = [1, 2, 3, 4, 5, 6]
  integer, pointer :: q(:)
  i = 1
  print *, integer_kinds(1), integer_kinds(i), integer_kinds(1:2)
  a = character_kinds
  print *, a(1), rk(1), integer_kinds(2:3) + 1
  c = ['a', 'b', c_null_char]
  print *, iachar(c)
  c(1:1) = c_null_char
  b = 'ab'//c_null_char
  print *, len(b), iachar(b(3:3)), c(2) == c_null_char, c(1) == c_null_char
  call from(numbers)
contains
  subroutine from(x)
    integer, target :: x(:)
    type(c_ptr) :: place
    place = c_loc(x(5:))
    call c_f_pointer(place, q, [2])
    print *, q
  end subroutine
end program
