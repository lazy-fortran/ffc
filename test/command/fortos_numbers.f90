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
  integer(8) function now()                          ! the loader answers with the number of the call: 29
    integer :: i
    now = 0
    do i = 1, 3                                      ! so that it becomes a part of this function
      call system_clock(now)
      if (now > 0) exit
    end do
  end function now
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
  write (*, '(i0, 1x, i0, 1x, f0.1, 1x, a, 2(1x, i0))') total(list), total(many) + total(zeros), sum(part), word, third + own, now()
  stop 3, quiet=.true.
end program numbers
