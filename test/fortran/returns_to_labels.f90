!$fo language(gnu)
module several
  implicit none
  interface choose
    module procedure with_labels, without_labels
  end interface
contains
  subroutine with_labels(i, *, *, *)
    integer, intent(inout) :: i
    i = i + 1
    if (i > 3) return
    return i
  end subroutine with_labels
  subroutine without_labels(i)
    integer, intent(inout) :: i
    i = -i
  end subroutine without_labels
end module several

subroutine outside(n, *, text, *)
  integer :: n, m
  character(*) :: text
  return n
  entry further(m, *, *, *)
  return m - 1
end subroutine outside

subroutine pass_on(f, n, *)
  external :: f
  integer :: n
  call f(n, *10, 'abc', *20)
  print *, 'none'
  return
10 print *, 'first'
  return 1
20 print *, 'second'
end subroutine pass_on

program returns_to_labels
  use several
  implicit none
  external :: outside
  integer :: k, i, n
  do k = -1, 4
    i = k
    call choose(i, *1, *2, *3)
    print *, k, 'usual', i
    cycle
1   print *, k, 'one', i
    cycle
2   print *, k, 'two', i
    cycle
3   print *, k, 'three', i
  end do
  call choose(i)
  print *, i
  do n = 0, 3
    call pass_on(outside, n, *40)
    print *, n, 'behind'
40  if (n > 0) call further(n, *50, *60, *60)
    print *, n, 'usual'
    cycle
50  print *, n, 'fifty'
    cycle
60  print *, n, 'sixty'
  end do
end program returns_to_labels
