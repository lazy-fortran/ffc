! ru, rd, rz, rn, rc and round=
program output_rounding
  implicit none
  real, parameter :: x(8) = [1.123, -1.123, 1.129, -1.129, 0.125, 0.375, 0.00001, -99.996]
  character(len=2), parameter :: way(6) = ['ru', 'rd', 'rz', 'rn', 'rc', 'rp']
  integer :: i, k
  do i = 1, size(way)
    print '(a, 8('//way(i)//', f8.2))', way(i), x
    print '(a, 4('//way(i)//', es11.3, e11.3e1))', way(i), x
    print '(a, 4('//way(i)//', en12.1, -2pf9.3, 0p))', way(i), x
    print '(a, 4('//way(i)//', f12.3))', way(i), (0.0005d0*k, -0.0005d0*k, k=1, 2)
  end do
  write (*, '(f8.2)', round='up') 1.001
  write (*, '(f8.2)', round='down') 1.009
  write (*, '(2f8.2)', round='zero') 1.009, -1.009
end program output_rounding
