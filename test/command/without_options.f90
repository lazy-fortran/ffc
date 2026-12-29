! Its assignments allocate, and it reads behind the end of an array whose memory goes on, which nobody checks here
program without_options
  use own_options, only: count_calls, copy_part
  implicit none
  integer, allocatable :: a(:)
  integer :: k, n
  do k = 1, 3
    a = some(k)
    call count_calls(n)
    print *, size(a), a, n
  end do
  call copy_part(a, some(3))
  print *, a, last([5, 6, 7], 3)
contains
  function some(n) result(list)
    integer, intent(in) :: n
    integer, allocatable :: list(:)
    integer :: i
    list = [(i*i, i = 1, n)]
  end function some
  integer function last(list, n)
    integer, intent(in) :: list(2), n
    last = list(n)
  end function last
end program without_options
