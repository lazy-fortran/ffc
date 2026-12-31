! Assignments between sections of one array with equal and different subscripts
program parallel_sections
  implicit none
  type :: box
    integer :: v(4, 4)
  end type box
  integer :: a(4, 4), i, k, best, list(2)
  type(box) :: b(2)
  a = reshape([(i, i=1, 16)], [4, 4])
  k = 2
  best = 3
  a(k:, 1) = a(k:, 1) + 100*a(k:, best)
  print '(16i5)', a
  a(k:, 1) = a(k:, 1) - a(k:, k - 1)*a(1, 1)         ! the same column
  print '(16i5)', a
  a(k, :) = a(best, :)
  print '(16i5)', a
  a(2:4, k) = a(1:3, k)                              ! other sections of the same column
  print '(16i5)', a
  a(4:1:-1, k) = a(1:4, k)
  print '(16i5)', a
  list = [2, 1]
  a(list, 3) = a([1, 2], 3) + a(list, 3)
  print '(16i5)', a
  a(:, 4) = a(4, :)                                  ! a row into a column that crosses it
  print '(16i5)', a
  b(1)%v = a
  b(2)%v = 2*a
  b(1)%v(2:, 1) = b(1)%v(2:, 2) + b(2)%v(2:, 1)
  b(1)%v(2:, 1) = b(1)%v(:3, 1)
  print '(16i5)', b(1)%v
end program parallel_sections
