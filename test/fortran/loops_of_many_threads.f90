! do concurrent with enough work for several threads: all indices, variables of a round, values behind the loop, reduce in each form and
! arguments of procedures. The results are the same with one thread
module many_rounds
  implicit none
  integer, parameter :: dp = kind(1d0)
  type :: cell
    real(dp) :: x(3) = 1
    integer :: k = 7
  end type cell
contains
  pure subroutine step(a, b, c)
    real(dp), intent(in) :: a
    real(dp), intent(out) :: b
    real(dp), intent(inout) :: c
    b = sqrt(a) + 1
    c = c + b
  end subroutine step

  pure real(dp) function series(x, n)
    real(dp), intent(in) :: x
    integer, intent(in) :: n
    integer :: k
    series = 0
    do k = 1, n
      series = series + x/(k*k + x)
    end do
  end function series

  subroutine fill(a, n, m)
    integer, intent(in) :: n, m
    integer, intent(out) :: a(n, 0:m)
    integer :: i, j, t
    a = -1
    do concurrent (i = 1:n, j = 0:m, mod(i + j, 3) > 0)
      t = i*1000
      a(i, j) = t + j
    end do
  end subroutine fill

  subroutine backwards(a, last)
    integer, intent(inout) :: a(:)
    integer, intent(out) :: last
    integer :: i, k
    last = 0
    k = 17
    do concurrent (i = size(a):1:-2)
      a(i - 1) = -i
      if (i == 50000) last = i                       ! one round alone gives it a value
    end do
    last = last + k
  end subroutine backwards

  subroutine sums(x, results, whole, truth)
    real(dp), intent(in) :: x(:)
    real(dp), intent(out) :: results(4)
    integer, intent(out) :: whole(4)
    logical, intent(out) :: truth(2)
    real(dp) :: s, p, largest, smallest
    integer :: n, bits, other, both, i
    logical :: each, one
    s = 0.5_dp
    p = 2
    largest = -1
    smallest = 1e9_dp
    n = 3
    bits = 0
    other = 0
    both = -1
    each = .true.
    one = .false.
    do concurrent (i = 1:size(x)) reduce(+: s, n) reduce(*: p) reduce(max: largest) reduce(min: smallest) &
        reduce(ior: bits) reduce(ieor: other) reduce(iand: both) reduce(.and.: each) reduce(.or.: one)
      s = s + x(i)
      n = n + 1
      if (mod(i, 1000) == 0) p = p*1.001_dp
      largest = max(largest, x(i))
      smallest = min(smallest, x(i))
      bits = ior(bits, i)
      other = ieor(other, i*3)
      both = iand(both, i + 2**20)
      each = each .and. x(i) > 0
      one = one .or. i == 777
    end do
    results = [s, p, largest, smallest]
    whole = [n, bits, other, both]
    truth = [each, one]
  end subroutine sums

  subroutine histogram(x, count)                     ! an array with reduce
    real(dp), intent(in) :: x(:)
    integer, intent(out) :: count(5)
    integer :: i, k
    count = 0
    do concurrent (i = 1:size(x)) local(k) reduce(+: count)
      k = int(x(i)*5) + 1
      count(k) = count(k) + 1
    end do
  end subroutine histogram

  subroutine local_things(a, n, first)
    integer, intent(in) :: n, first
    real(dp), intent(out) :: a(:)
    real(dp) :: work(4), line(n), start
    type(cell) :: c
    integer :: i, k
    line = 5
    start = first
    do concurrent (i = 1:size(a)) local(work, c, k) local_init(line, start) shared(a)
      do k = 1, 4
        work(k) = i*k
      end do
      start = start + 1                              ! each round begins with the value from outside
      line(1) = line(1) + 1
      c%x(2) = c%x(2) + i
      a(i) = sum(work) + line(1) + line(n) + start + sum(c%x) + c%k
      c%k = 0
    end do
    a(1) = a(1) + line(1) + start
  end subroutine local_things

  subroutine calls(x, y, z)
    real(dp), intent(in) :: x(:)
    real(dp), intent(out) :: y(:)
    real(dp), intent(inout) :: z(:)
    integer :: i
    do concurrent (i = 1:size(x))
      call step(x(i), y(i), z(i))
      y(i) = y(i) + series(x(i), 5)
    end do
  end subroutine calls

  subroutine nested(a, total)
    real(dp), intent(inout) :: a(:, :)
    integer, intent(out) :: total
    integer :: i, j, k
    real(dp) :: above
    total = 0
    do concurrent (j = 1:size(a, 2)) reduce(+: total)
      above = 0
      do concurrent (i = 1:size(a, 1))
        a(i, j) = i + j
      end do
      do k = 1, 10
        if (k == 3) cycle
        if (k > 8) cycle
        above = above + a(k, j)
      end do
      where (a(:, j) > 100) a(:, j) = above
      select case (mod(j, 3))
      case (0)
        total = total + 1
      case (1:)
        total = total + 100
      end select
    end do
  end subroutine nested

  subroutine without_rounds(n, kept, s)
    integer, intent(in) :: n
    integer, intent(inout) :: kept
    real(dp), intent(inout) :: s
    integer :: i
    do concurrent (i = 1:n) reduce(+: s)
      kept = i
      s = s + 1
    end do
  end subroutine without_rounds
end module many_rounds

program loops_of_many_threads
  use many_rounds
  implicit none
  integer, parameter :: n = 300000
  integer, allocatable :: a(:, :), line(:)
  real(dp), allocatable :: x(:), y(:), z(:), b(:, :)
  real(dp) :: results(4), s
  integer :: whole(4), count(5), i, j, last, total, kept
  logical :: truth(2)
  allocate (a(501, 0:400), line(100000), x(n), y(n), z(n), b(300, 500))
  call fill(a, 501, 400)
  do j = 0, 400
    do i = 1, 501
      if (a(i, j) /= merge(i*1000 + j, -1, mod(i + j, 3) > 0)) error stop 'other element'
    end do
  end do
  line = 0
  call backwards(line, last)
  print *, last, line(1:4), line(99997:)
  do i = 1, size(line)
    if (line(i) /= merge(-i - 1, 0, mod(i, 2) == 1)) error stop 'other line'
  end do
  do i = 1, n
    x(i) = mod(i*7919_8, 1000003_8)/1000003.0_dp
  end do
  call sums(x, results, whole, truth)
  print '(4f16.6)', results
  print *, whole, truth
  call histogram(x, count)
  print *, count, sum(count)
  call local_things(y, 3, 2)
  do i = 2, n
    if (abs(y(i) - (10*i + 6 + 5 + 3 + 3 + i + 7)) > 1e-9_dp) error stop 'other local variable'
  end do
  print '(2f12.3)', y(1:2)
  z = 1
  call calls(x, y, z)
  do i = 1, n
    if (abs(z(i) - (sqrt(x(i)) + 2)) > 1e-12_dp) error stop 'other argument'
    if (abs(y(i) - (sqrt(x(i)) + 1 + series(x(i), 5))) > 1e-12_dp) error stop 'other result'
  end do
  call nested(b, total)
  do j = 1, 500
    do i = 1, 300
      if (abs(b(i, j) - merge(i + j, 33 + 7*j, i + j <= 100)) > 1e-9_dp) error stop 'other matrix'
    end do
  end do
  print *, total
  kept = 11
  s = 2
  call without_rounds(0, kept, s)
  print *, kept, s
  call without_rounds(1, kept, s)
  print *, kept, s
end program loops_of_many_threads
