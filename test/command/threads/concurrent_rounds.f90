! A do concurrent with much work: its sum, and whether more than one thread had a part of it
program concurrent_rounds
  use, intrinsic :: iso_c_binding, only: c_intptr_t
  implicit none
  interface
    pure function pthread_self() bind(c) result(thread)
      import :: c_intptr_t
      integer(c_intptr_t) :: thread
    end function pthread_self
  end interface
  integer, parameter :: n = 200000
  integer(c_intptr_t) :: thread(n)
  real(kind(1d0)) :: total, x
  integer :: i, k
  total = 0
  do concurrent (i = 1:n) local(x, k) reduce(+: total)
    x = i
    do k = 1, 50
      x = sqrt(x + k)*1.1d0
    end do
    total = total + x
    thread(i) = pthread_self()
  end do
  print *, transfer(total, 0_8), any(thread /= thread(1))
end program concurrent_rounds
