! One value for all elements of a component, in a data statement, in an assignment and inside of loops over other arrays
program one_value_for_elements
  implicit none
  type :: row
    integer :: m(7)
  end type row
  type :: table
    type(row) :: rows(3)
    integer :: last
  end type table
  type(row) :: first, second, all(4)
  type(table) :: whole
  integer :: i
  data first / row(12) /
  data whole / table(row(5), 6) /
  second = row(first%m(2) + 1)
  all = [(row(i*i), i = 1, 4)]
  print *, first%m
  print *, second%m
  print *, (whole%rows(i)%m, i = 1, 3), whole%last
  print *, (all(i)%m, i = 1, 4)
  print *, sum(first%m*[(i, i = 1, 7)])
end program one_value_for_elements
