! More live values than registers around a loop with three ways out: each value keeps what it had before the loop
module texts
  implicit none
contains
  subroutine longest(text, n, last, head, older, state, length, place, left, checks)
    integer, intent(in) :: n, text(n), last, older(n)
    integer, intent(inout) :: head(0:15), state(6)
    integer, intent(out) :: length(n), place(n), left(n), checks
    integer :: i, k, candidate, best, best_at, tries, a, b, c, d, e, f
    a = state(1); b = state(2); c = state(3); d = state(4); e = state(5); f = state(6)
    checks = 0
    do i = 1, n
      candidate = head(text(i))
      best = 0
      best_at = 0
      tries = 0
      do while (candidate > 0 .and. tries < 5)
        k = 0
        do
          if (k >= 9) exit
          if (i + k > last) exit
          if (text(candidate + k) /= text(i + k)) exit
          k = k + 1
        end do
        if (k > best) then
          best = k
          best_at = candidate
        end if
        candidate = older(candidate)
        tries = tries + 1
        checks = checks + k
      end do
      head(text(i)) = i
      length(i) = best
      place(i) = best_at
      left(i) = iand(a + 3*b + 5*c + 7*d + 11*e + 13*f, 1023)
      a = iand(b + best, 255); b = iand(c + tries, 255); c = iand(d + i, 255)
      d = iand(e + best_at, 255); e = iand(f + k_of(best, tries), 255); f = iand(a + i, 255)
    end do
    state = [a, b, c, d, e, f]
  end subroutine longest
  pure integer function k_of(x, y)
    integer, intent(in) :: x, y
    k_of = 2*x + y
  end function k_of
end module texts

program many_live_values
  use texts
  implicit none
  integer, parameter :: n = 400
  integer :: text(n), older(n), head(0:15), state(6), length(n), place(n), left(n), checks
  integer :: i, j, k, best, best_at, tries, all_checks, now(6), new(6), sum_of
  do i = 1, n
    text(i) = mod(i*i/7 + i/13, 4)
  end do
  older = 0
  head = 0
  do i = 1, n                                        ! the nearest earlier place with the same number
    do j = i - 1, 1, -1
      if (text(j) == text(i)) exit
    end do
    older(i) = max(j, 0)
  end do
  state = [1, 2, 3, 4, 5, 6]
  now = state
  call longest(text, n, n, head, older, state, length, place, left, checks)
  all_checks = 0
  do i = 1, n                                        ! the same with whole arrays
    best = 0; best_at = 0; tries = 0
    j = older(i)
    do tries = 0, 4
      if (j == 0) exit
      k = same(j, i)
      all_checks = all_checks + k
      if (k > best) then
        best = k; best_at = j
      end if
      j = older(j)
    end do
    if (length(i) /= best .or. place(i) /= best_at) error stop 'length'
    sum_of = dot_product([1, 3, 5, 7, 11, 13], now)
    if (left(i) /= iand(sum_of, 1023)) error stop 'values behind the loop'
    new(1) = now(2) + best; new(2) = now(3) + tries; new(3) = now(4) + i
    new(4) = now(5) + best_at; new(5) = now(6) + 2*best + tries
    new = iand(new, 255)
    new(6) = iand(new(1) + i, 255)
    now = new
  end do
  if (checks /= all_checks) error stop 'checks'
  if (any(state /= now)) error stop 'state'
  print '(a)', 'ok'
contains
  integer function same(a, b)
    integer, intent(in) :: a, b
    integer :: most
    most = max(0, min(9, n - b + 1, n - a + 1))
    same = findloc([text(a:a + most - 1) /= text(b:b + most - 1), .true.], .true., 1) - 1
  end function same
end program many_live_values
