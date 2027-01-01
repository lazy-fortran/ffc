! Quotients and remainders by constants in loops with several rounds at once, also of negative numbers, against a real division
program quotients_in_lanes
  implicit none
  integer, parameter :: n = 205
  integer :: a(n), i, wrong
  real(8) :: q(n)
  integer(8) :: b(n), c(n)
  wrong = 0
  do i = 1, n - 5
    a(i) = (i - 101)*21474836
  end do
  a(n - 4:) = [huge(1), -huge(1) - 1, -1, 0, 1]
  do i = 1, n
    q(i) = a(i)/2
  end do
  call compare(2)
  do i = 1, n
    q(i) = a(i)/3
  end do
  call compare(3)
  do i = 1, n
    q(i) = a(i)/7
  end do
  call compare(7)
  do i = 1, n
    q(i) = a(i)/16
  end do
  call compare(16)
  do i = 1, n
    q(i) = a(i)/1000003
  end do
  call compare(1000003)
  do i = 1, n
    q(i) = mod(a(i), 7)*7.0d0
  end do
  do i = 1, n
    if (nint(q(i)) /= 7*(a(i) - int(a(i)/7.0d0)*7)) wrong = wrong + 1
  end do
  do i = 1, n                                        ! of the counter itself
    a(i) = mod(i*i + i/7, 251) - i/3
  end do
  do i = 1, n
    if (a(i) /= i*i + int(i/7.0d0) - 251*int((i*i + int(i/7.0d0))/251.0d0) - int(i/3.0d0)) wrong = wrong + 1
  end do
  do i = 1, n
    b(i) = 3*int(a(i), 8)*(i - 100)*1000003
  end do
  do i = 1, n
    c(i) = b(i)/8
  end do
  do i = 1, n
    if (c(i) /= int(real(b(i), 8)/8, 8)) wrong = wrong + 1
  end do
  do i = 1, n
    c(i) = shifta(b(i), 5)
  end do
  do i = 1, n
    if (c(i) /= floor(real(b(i), 8)/32, 8)) wrong = wrong + 1
  end do
  if (wrong > 0) error stop 'quotients in lanes are wrong'
  print '(a)', 'quotients are right'
contains
  subroutine compare(d)
    integer, intent(in) :: d
    integer :: k
    do k = 1, n
      if (int(q(k)) /= int(real(a(k), 8)/d)) wrong = wrong + 1
    end do
  end subroutine compare
end program quotients_in_lanes
