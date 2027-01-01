! transpose of numbers of each kind: into other arrays, into the matrix itself, into new memory, and as a part of expressions
module transposed
  implicit none
  integer, parameter :: dp = kind(1d0)
  type :: pair
    real(dp) :: a(4, 4), b(4, 4)
  end type pair
contains
  subroutine fill(a)
    real(dp), intent(out) :: a(:, :)
    integer :: i, j
    do j = 1, size(a, 2)
      do i = 1, size(a, 1)
        a(i, j) = 100*i + j
      end do
    end do
  end subroutine fill

  logical function is_turned(b)                      ! b(i, j) has the value that fill gave to the element (j, i)
    real(dp), intent(in) :: b(:, :)
    integer :: i, j
    is_turned = .true.
    do j = 1, size(b, 2)
      do i = 1, size(b, 1)
        if (b(i, j) /= 100*j + i) is_turned = .false.
      end do
    end do
  end function is_turned

  subroutine into_dummy(a, b)
    real(dp), intent(in) :: a(:, :)
    real(dp), intent(out) :: b(:, :)
    b = transpose(a)
  end subroutine into_dummy
end module transposed

program test_transposed
  use transposed
  implicit none
  integer :: n
  real(dp), allocatable :: a(:, :), b(:, :), wide(:, :)
  real(dp), target :: square(5, 5)
  real(dp), pointer :: p(:, :), q(:, :)
  complex(dp) :: z(2, 3), w(3, 2)
  logical :: l(2, 3)
  integer(1) :: small(3, 2)
  character(2) :: text(2, 3)
  type(pair) :: s
  real(dp) :: vector(6), common_a(3, 3), common_b(3, 3)
  equivalence (common_a(2, 1), common_b(1, 1))
  do n = 1, 11
    allocate (a(n, n + 3), wide(2*n, n + 3))
    call fill(a)
    b = transpose(a)                                 ! gets its shape here, later another one
    if (any(shape(b) /= [n + 3, n]) .or. .not. is_turned(b)) error stop 'another array'
    b = transpose(matrix=a)*2 - transpose(a)
    if (.not. is_turned(b)) error stop 'an expression'
    b = -1
    call into_dummy(a, b)
    if (.not. is_turned(b)) error stop 'an argument'
    wide = -1
    wide(2:2*n:2, :) = a
    b = -1
    b(:, n:1:-1) = transpose(wide(2*n:2:-2, :))
    if (.not. is_turned(b)) error stop 'a section'
    a = transpose(a)                                 ! the matrix changes its shape
    if (any(shape(a) /= [n + 3, n]) .or. .not. is_turned(a)) error stop 'itself'
    b = transpose(transpose(a))
    if (.not. is_turned(b)) error stop 'twice'
    deallocate (a, wide)
  end do
  call fill(square)
  square = transpose(square)
  if (.not. is_turned(square)) error stop 'a square itself'
  call fill(square)
  square(1:3, 1:3) = transpose(square(1:3, 1:3))
  if (.not. is_turned(square(1:3, 1:3)) .or. square(4, 1) /= 401 .or. square(1, 4) /= 104) error stop 'a part of itself'
  call fill(square)
  p => square(1:4, 1:4)
  q => square(2:5, 2:5)
  q = transpose(p)
  if (any(q(1, :) /= [101, 201, 301, 401]) .or. any(q(:, 4) /= [401, 402, 403, 404])) error stop 'pointers'
  call fill(s%a)
  s%b = transpose(s%a)
  if (.not. is_turned(s%b)) error stop 'a component'
  call fill(common_a)
  common_b = transpose(common_a)
  if (.not. is_turned(common_b)) error stop 'the same memory'
  z = reshape([(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)], [2, 3])
  w = transpose(z)
  if (any(w(:, 2) /= [(3, 4), (7, 8), (11, 12)]) .or. any(transpose(conjg(w)) /= conjg(z))) error stop 'complex numbers'
  l = reshape([.true., .false., .false., .true., .true., .true.], [2, 3])
  if (any(transpose(l) .neqv. reshape([.true., .false., .true., .false., .true., .true.], [3, 2]))) error stop 'truths'
  small = transpose(reshape([integer(1) :: 1, 2, 3, 4, 5, 6], [2, 3]))
  if (any(small /= reshape([1, 3, 5, 2, 4, 6], [3, 2]))) error stop 'short numbers'
  text = reshape(['ab', 'cd', 'ef', 'gh', 'ij', 'kl'], [2, 3])
  if (any(transpose(text) /= reshape(['ab', 'ef', 'ij', 'cd', 'gh', 'kl'], [3, 2]))) error stop 'texts'
  vector = reshape(transpose(reshape([1, 2, 3, 4, 5, 6], [2, 3])), [6])
  if (any(vector /= [1, 3, 5, 2, 4, 6])) error stop 'a vector'
  print '(a)', 'transposed matrices are right'
end program test_transposed
