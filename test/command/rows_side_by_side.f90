! Elements side by side in arrays whose distance between elements is known only at run time, and descriptors that change between
! stores of real numbers. All values are whole numbers, so each sum is exact in any order
module rows_of_arrays
  implicit none
  integer, parameter :: dp = kind(1d0), sp = kind(1e0), rows = 48, columns = 7
  type :: point
    real(dp) :: x, y, z
  end type point
  type :: part
    real(dp), allocatable :: v(:, :)
  end type part
contains
  subroutine add_rows(b, w, m, first)                ! the short sections become single operations within the loop over i
    real(dp), intent(inout) :: b(:, :)
    real(dp), intent(in) :: w(:), m(3, 6)
    integer, intent(in) :: first
    integer :: e, i, k
    do e = 1, 3
      k = first
      do i = 1, size(w)
        b(k:k + 5, e) = b(k:k + 5, e) + w(i)*m(e, :)
        b(k + 5:k:-1, e + 3) = b(k + 5:k:-1, e + 3) - w(i)*m(e, :)
        k = k + 6
      end do
    end do
  end subroutine add_rows

  subroutine add_one_row(b, w, m, first)
    real(dp), intent(inout) :: b(:)
    real(dp), intent(in) :: w(:), m(6)
    integer, intent(in) :: first
    integer :: i, k
    k = first
    do i = 1, size(w)
      b(k:k + 5) = b(k:k + 5) + w(i)*m
      k = k + 6
    end do
  end subroutine add_one_row

  subroutine add_short_row(b, w, m, first)
    real(sp), intent(inout) :: b(:)
    real(sp), intent(in) :: w(:), m(6)
    integer, intent(in) :: first
    integer :: i, k
    k = first
    do i = 1, size(w)
      b(k:k + 5) = b(k:k + 5) + w(i)*m
      k = k + 6
    end do
  end subroutine add_short_row

  subroutine add_known_rows(a, g, w, q)              ! six elements, as declared, with other first indices. q is not known
    integer, intent(in) :: q
    real(dp), intent(inout) :: a(0:5, q)
    real(dp), intent(in) :: g(:, :), w(:)
    real(dp) :: row(-1:4, -2:q - 3)
    integer :: i, j
    row = 0
    do j = 1, q
      do i = 1, size(w)
        row(:, j - 3) = row(:, j - 3) + w(i)*g(:, i)
      end do
      row(-1, j - 3) = row(-1, j - 3) + 1000*j
      a(:, j) = a(:, j) + row(:, j - 3)
      a(ubound(a, 1), j) = a(5, j) + lbound(row, 2)
    end do
  end subroutine add_known_rows

  subroutine check(is_right, what)
    logical, intent(in) :: is_right
    character(len=*), intent(in) :: what
    if (is_right) return
    print '(2a)', 'wrong: ', what
    error stop 1
  end subroutine check

  subroutine check_rows(step, name)                  ! every step-th row, step < 0: from the last one
    integer, intent(in) :: step
    character(len=*), intent(in) :: name
    procedure(add_rows), pointer :: add
    real(dp) :: all(rows*abs(step), columns), expected(rows*abs(step), columns), w(7), m(3, 6)
    integer :: e, i, j, start, row
    add => add_rows                                  ! its text does not stand in place of the call
    w = [(2*i + 1, i=1, 7)]
    m = reshape([(i*i - 40, i=1, 18)], [3, 6])
    all = reshape([(mod(13*i, 101), i=1, size(all))], shape(all))
    expected = all
    start = 1
    if (step < 0) start = rows*abs(step)
    do e = 1, 3
      do i = 1, 7
        do j = 1, 6
          row = start + (1 + 6*(i - 1) + j - 1)*step
          expected(row, e) = expected(row, e) + w(i)*m(e, j)
          expected(row, e + 3) = expected(row, e + 3) - w(i)*m(e, 7 - j)
        end do
      end do
    end do
    if (step > 0) call add(all(::step, :), w, m, 2)
    if (step < 0) call add(all(size(all, 1)::step, :), w, m, 2)
    call check(all(1, 1) == expected(1, 1) .and. maxval(abs(all - expected)) == 0, name)
  end subroutine check_rows

  subroutine check_parts()
    procedure(add_one_row), pointer :: add
    procedure(add_short_row), pointer :: add_short
    type(point) :: p(rows)
    real(sp) :: short(rows, 3)
    real(dp) :: expected(rows)
    integer :: i, j
    add => add_one_row
    add_short => add_short_row
    p = [(point(i, 2*i, 3*i), i=1, rows)]
    expected = [(2*i, i=1, rows)]
    short = -1
    short(:, 2) = [(2*i, i=1, rows)]
    do i = 1, 5
      do j = 1, 6
        expected(3 + 6*(i - 1) + j) = expected(3 + 6*(i - 1) + j) + real(i*(j + 7), dp)
      end do
    end do
    call add(p%y, [(real(i, dp), i=1, 5)], [(real(j + 7, dp), j=1, 6)], 4)
    call check(all(p%y == expected) .and. all(p%x == [(i, i=1, rows)]) .and. all(p%z == [(3*i, i=1, rows)]), 'components')
    call add_short(short(:, 2), [(real(i), i=1, 5)], [(real(j + 7), j=1, 6)], 4)
    call check(all(short(:, 2) == expected) .and. all(short(:, 1) == -1) .and. all(short(:, 3) == -1), 'real32')
  end subroutine check_parts

  subroutine check_known_rows()                      ! the sections have gaps in both directions
    procedure(add_known_rows), pointer :: add
    real(dp) :: all(13, 9), expected(13, 9), g(12, 5), w(5)
    integer :: i, j, k
    add => add_known_rows
    all = reshape([(i, i=1, size(all))], shape(all))
    g = reshape([(mod(7*i, 31), i=1, size(g))], shape(g))
    w = [(i, i=1, 5)]
    expected = all
    do j = 1, 4
      do k = 1, 6
        do i = 1, 5
          expected(2*k, 2*j) = expected(2*k, 2*j) + w(i)*g(2*k - 1, i)
        end do
      end do
      expected(2, 2*j) = expected(2, 2*j) + 1000*j
      expected(12, 2*j) = expected(12, 2*j) - 2
    end do
    call add(all(2:12:2, 2:8:2), g(1:11:2, :), w, 4)
    call check(all(1, 1) == 1 .and. maxval(abs(all - expected)) == 0, 'known numbers of rows')
  end subroutine check_known_rows

  subroutine check_moving_descriptor()               ! stores of real numbers stand between changes of the descriptors
    real(dp), target :: a(20, 20)
    real(dp), pointer :: column(:)
    type(part) :: s(3)
    integer :: i, j, k
    a = 0
    column => a(:, 1)
    do i = 1, 20
      column(i) = i
      if (mod(i, 5) == 0) column => a(:, i/5 + 1)
      column(1) = column(1) + 100
    end do
    call check(a(1, 1) == 401 .and. a(5, 1) == 5 .and. a(6, 2) == 6 .and. a(1, 2) == 500 .and. a(1, 5) == 100 .and. &
               sum(a) == 210 + 2000, 'pointer')
    do i = 1, 3
      allocate (s(i)%v(i, 4), source=real(i, dp))
    end do
    do k = 1, 4
      do i = 1, 3
        do j = 1, 4
          s(i)%v(:, j) = s(i)%v(:, j) + k
        end do
        s(i)%v = reshape(s(i)%v, [size(s(i)%v, 1) + 1, 4], pad=[0.0_dp])
      end do
    end do
    do i = 1, 3
      call check(all(shape(s(i)%v) == [i + 4, 4]) .and. sum(s(i)%v) == expected_sum(i), 'component')
    end do
  end subroutine check_moving_descriptor

  function expected_sum(i) result(total)             ! of i*4 numbers i. Each round adds k to each element, then a row of zeros
    integer, intent(in) :: i
    real(dp) :: total
    integer :: k
    total = 4*i*i
    do k = 1, 4
      total = total + 4*k*(i + k - 1)
    end do
  end function expected_sum
end module rows_of_arrays

program rows_side_by_side
  use rows_of_arrays
  implicit none
  call check_rows(1, 'without gaps')
  call check_rows(2, 'every second row')
  call check_rows(3, 'every third row')
  call check_rows(-1, 'backwards')
  call check_rows(-2, 'backwards, every second row')
  call check_parts()
  call check_known_rows()
  call check_moving_descriptor()
  print '(a)', 'rows side by side are right'
end program rows_side_by_side
