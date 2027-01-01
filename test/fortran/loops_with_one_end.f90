!$fo language(gnu)
! A jump to the common end of nested loops goes into the inner one, which then is entered from a block behind its head
program loops_with_one_end
  integer :: i, j, l, k, n
  k = 0
  do 10 i = 1, 3
    if (i == 2) go to 10
    do 10 j = 1, 4
      k = k + 1
10 continue
  if (k /= 8 .or. i /= 4) error stop 1
  k = 0
  do 20 i = 1, 2
    do 20 j = 1, 3
      if (j == 2) go to 20
      do 20 l = 1, 2
        k = k + 1
20 continue
  if (k /= 8 .or. i /= 3 .or. j /= 4) error stop 2
  k = 0
  do 30 i = 1, 3
    n = 0
    do while (n < 2)
      n = n + 1
      if (i == 2) go to 30
    end do
    do 30 j = 1, 2
      do 30 l = 1, 2
        k = k + 1
30 continue
  if (k /= 8 .or. i /= 4 .or. n /= 2) error stop 3
end program loops_with_one_end
