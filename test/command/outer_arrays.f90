! Arrays of an outer procedure in parallel regions and internal procedures: new ones in each round of a loop, others that an
! internal procedure replaces, and arguments. Components begin with values from reshape
module outer_arrays
  implicit none
  type basis
    real(8) :: nodes(2, 3) = reshape([0d0, 0d0, 1d0, 0d0, 0d0, 1d0], [2, 3])
    integer :: turned(2, 2) = reshape([1, 2, 3, 4], [2, 2], order=[2, 1])
    integer :: filled(2, 2) = reshape([5, 6], [2, 2], pad=[7])
    real :: few(2) = reshape([1, 2, 3], [2])
    character(2) :: c(2, 1) = reshape(['a', 'b'], [2, 1])
    integer :: n = 3
  end type
  type only_data
    real(8) :: nodes(2, 2) = reshape([1d0, 2d0, 3d0, 4d0], [2, 2])
    integer :: whole(3) = reshape([7, 8, 9], [3])
  end type
contains
  subroutine work(a, key, total)
    integer, intent(inout) :: a(:)
    integer, intent(in) :: key(:)
    integer, intent(out) :: total(4)
    integer, allocatable :: count(:)
    integer :: i, k, n
    total = 0
    do n = 1, 12
      block
        integer :: own(3*n), other(n)
        !$omp parallel do num_threads(2)
        do i = 1, size(own)
          own(i) = i*n + key(mod(i, size(key)) + 1)
        end do
        !$omp parallel do num_threads(2)
        do i = 1, n
          other(i) = own(3*i) - own(i)
        end do
        call add_up()
        total(1) = total(1) + sum(own) - sum(other)
      contains_nothing: do i = 1, n
          total(2) = total(2) + other(i)*i
        end do contains_nothing
      end block
    end do
    allocate (count(3)); count = 0
    do n = 1, 20
      do i = 1, size(key)
        k = mod(key(i) + n, 40) + 1
        if (k > size(count)) call enlarge(k)
        count(k) = count(k) + 1
      end do
    end do
    !$omp parallel do num_threads(2) private(k)
    do i = 1, size(key)
      do k = 1, size(count)
        a(i) = a(i) + count(k)*key(i)
      end do
    end do
    total(3) = sum(count*[(i, i=1, size(count))])
  contains
    subroutine enlarge(k)
      integer, intent(in) :: k
      integer, allocatable :: more(:)
      integer :: j
      allocate (more(k)); more = 0
      do j = 1, size(count); more(j) = count(j); end do
      call move_alloc(more, count)
      do j = 1, size(count); total(4) = total(4) + count(j); end do
    end subroutine
    subroutine add_up()
      integer :: j
      do j = 1, size(a)
        a(j) = a(j) + key(j)*n
      end do
    end subroutine
  end subroutine
  subroutine renew(b, d)
    type(basis), intent(out) :: b
    type(only_data), intent(out) :: d
    call show(b, d)
  end subroutine
  subroutine show(b, d)
    type(basis), intent(in) :: b
    type(only_data), intent(in) :: d
    print '(6f4.1, 8i3, 2f4.1, 2a3, i3, 4f4.1, 3i3)', b%nodes, b%turned, b%filled, b%few, b%c, b%n, d%nodes, d%whole
  end subroutine
end module
program t
  use outer_arrays
  implicit none
  type(basis) :: b
  type(only_data) :: d
  integer :: a(30), key(30), total(4), i
  call show(b, d)
  b%nodes = 9; b%filled = 1; d%nodes = 5; d%whole = 0
  call renew(b, d)
  a = [(i, i=1, 30)]; key = [(mod(i*7, 23), i=1, 30)]
  call work(a, key, total)
  print '(10i8)', total, a
end program
