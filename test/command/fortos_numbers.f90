! Data with values, zeros, addresses in data, and memory. The status is that of stop
module given
  implicit none
  integer, target :: list(4) = [1, 2, 3, 5]
  integer :: zeros(1000)
  real(8) :: part(2) = [200d0, 10.5d0]
  integer, pointer :: third => list(4)
  character(:), allocatable :: word
  integer :: own = 1                                 ! plain data in a program with one thread
  !$omp threadprivate(own)
contains
  integer function total(n)
    integer, intent(in) :: n(:)
    total = sum(n)
  end function total
end module given
program numbers
  use given
  implicit none
  integer, allocatable :: many(:)
  integer :: i
  zeros(4:) = 0
  many = [(i, i=0, 9)]
  word = 'text'
  own = own + 1
  write (*, '(i0, 1x, i0, 1x, f0.1, 1x, a, 1x, i0)') total(list), total(many) + total(zeros), sum(part), word, third + own
  stop 3, quiet=.true.
end program numbers
