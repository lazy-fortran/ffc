! The dimension of a reduction is known only while the program runs. Reductions of texts and of very large numbers
program reductions_along
  implicit none
  integer :: a(2, 3), i, d
  real(8) :: r(2, 3)
  character(len=3) :: words(2, 3), none(0)
  character(len=:), allocatable :: best
  a = reshape([3, 1, 4, 1, 5, 9], [2, 3])
  r = a
  words = reshape(['one ', 'two ', 'thr ', 'four', 'five', 'six '], [2, 3])
  do d = 1, 2
    print *, sum(a, d), '|', maxval(a, dim=d), '|', minloc(a, dim=d), '|', count(a > 2, d), '|', any(a > 4, d)
    print *, product(r, dim=d, mask=r > 1), norm2(r, d)
    print *, maxval(words, d), '|', minval(words, dim=d, mask=a > 1), '|', maxloc(words, dim=d)
  end do
  best = maxval(words)
  print *, best, len(best), minval(words), maxloc(words, back=.true.), minloc(words, mask=words > 'one')
  best = maxval(none)
  print *, iachar(best(1:1)), len(maxval(none))
  best = minval(none)
  print *, iachar(best(1:1))
  print *, norm2([3e30, 4e30]), norm2([3e-30, 4e-30]), norm2([(0d0, i=1, 3)])
end program reductions_along
