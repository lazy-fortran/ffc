! Local variables stay in registers unless a procedure inside changes them. Each number here is wrong if the host keeps an old value
module hosts
  implicit none
contains
  integer function counted(n) result(total)          ! by a call in a loop, under a condition
    integer, intent(in) :: n
    integer :: i, seen, own
    total = 0
    seen = 0
    own = 0
    do i = 1, n
      own = own + i
      if (mod(i, 3) == 0) call add_it(i)
      total = total + seen
    end do
    total = 1000*total + own
  contains
    recursive subroutine add_it(k)
      integer, intent(in) :: k
      if (k > 7) call add_it(k - 5)
      seen = seen + k
    end subroutine add_it
  end function counted

  subroutine call_twice(work)
    interface
      subroutine work(k)
        integer, intent(in) :: k
      end subroutine work
    end interface
    call work(2)
    call work(5)
  end subroutine call_twice

  integer function by_argument(start) result(x)      ! the procedure inside is called by one outside
    integer, intent(in) :: start
    integer :: steps, kept
    x = start
    steps = 1
    kept = 3
    call call_twice(change)
    x = 100*x + 10*steps + kept
  contains
    subroutine change(k)
      integer, intent(in) :: k
      x = x*k
      steps = steps + 1
    end subroutine change
  end function by_argument

  recursive integer function deep(level) result(sum_of)          ! each call has its own variables
    integer, intent(in) :: level
    integer :: mine, below
    mine = level
    below = 0
    if (level > 0) below = deep(level - 1)
    call double()
    sum_of = mine + 3*below
  contains
    subroutine double()
      mine = 2*mine + below
    end subroutine double
  end function deep

  subroutine parts(n, answer)                        ! components, elements, descriptors and texts
    integer, intent(in) :: n
    character(len=*), intent(out) :: answer
    type :: pair
      integer :: a = 1, b = 2
    end type pair
    type(pair) :: p, q
    integer, allocatable :: list(:)
    integer, pointer :: view(:)
    integer, target :: field(4)
    character(len=4) :: word
    integer :: i, s
    field = [1, 2, 3, 4]
    view => field
    allocate (list(n))
    list = 1
    word = 'abcd'
    s = 0
    do i = 1, 3
      s = 10*s + p%b + q%b + size(list) + view(1)
      call more(i)
    end do
    write (answer, '(4i8, 1x, a, 4i5)') s, size(list), sum(list), p%a + 10*p%b + 100*q%a + 1000*q%b, word, field
  contains
    subroutine more(k)
      integer, intent(in) :: k
      p%b = p%b + k
      list = [list, k]
      view => field(k:)
      word(k:k) = 'z'
      field(k) = field(k) + s
    end subroutine more
  end subroutine parts

  integer function two_ways(k) result(r)
    integer, intent(in) :: k
    integer :: other_way, m
    m = 5
    call next()
    r = m*k
    return
    entry other_way(k)
    m = 7
    call next()
    call next()
    other_way = m - k
  contains
    subroutine next()
      m = m + 1
    end subroutine next
  end function two_ways
end module hosts

program variables_of_hosts
  use hosts
  implicit none
  character(len=60) :: line
  integer :: i
  do i = 1, 13, 4
    print *, counted(i), by_argument(i), deep(i/3), two_ways(i), other_way(i)
  end do
  call parts(2, line)
  print "(a)", line
end program variables_of_hosts
