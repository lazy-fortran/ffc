program signals                    ! procedures for signals: signal as a function and as a subroutine, alarm
  implicit none
  integer :: count, old
  common /calls/ count
  external :: note
  count = 0
  call signal(10, note)
  call kill(getpid(), 10)
  if (count /= 1) stop 1
  call signal(10, 1, old)          ! 1: nothing happens
  if (old == 0) stop 2
  call kill(getpid(), 10)
  if (count /= 1) stop 3
  call signal(10, note, old)
  if (old /= 1) stop 4
  call kill(getpid(), 10)
  call kill(getpid(), 10)
  if (count /= 3) stop 5
  call alarm(5, note, old)
  if (old /= 0) stop 6
  call alarm(1, note, old)
  if (old /= 5) stop 7
  call sleep(2)
  if (count /= 4) stop 8
  print '(a)', 'right'
end program signals

subroutine note()
  implicit none
  integer :: count
  common /calls/ count
  count = count + 1
end subroutine note
