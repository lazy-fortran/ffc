! Each entry of a procedure has its own memory for arrays that share storage, and a temporary array stands beside it
integer function first_of(n)
  implicit none
  integer, intent(in) :: n
  integer :: second_of, a(4), b(2,2)
  equivalence (a(1), b(1,1))
  a = [n, n + 1, n + 2, n + 3]
  first_of = b(2,2)
  return
  entry second_of(n)
  b = n
  b(1,2) = 1
  second_of = a(3)*100 + a(4)
end function first_of

program shared_storage_of_entries
  implicit none
  integer, external :: first_of, second_of
  if (first_of(5) /= 8) error stop 1
  if (second_of(7) /= 107) error stop 2
  print *, first_of(1), second_of(3)
end program shared_storage_of_entries
