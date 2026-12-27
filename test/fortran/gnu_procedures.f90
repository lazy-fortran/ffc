!$fo language(gnu)
! Intrinsic procedures of the dialect gnu, as functions and with call
program gnu_procedures
  implicit none
  call files_as_functions()
  call files_with_call()
  call times_as_functions()
  call times_with_call()
  call numbers()
  call exit(7)

end program gnu_procedures

subroutine files_as_functions()
  implicit none
  integer :: v(13), s
  character(len=30) :: c
  character(len=200) :: d
  open (11, file='gnu.txt', status='replace')
  write (11, '(a)') 'abc'
  close (11)
  print *, access('gnu.txt', 'r'), access('none.txt', 'r'), chmod('gnu.txt', 'u-w,g=r'), stat('gnu.txt', v), v(8), v(3)
  print *, chmod('gnu.txt', '0644'), lstat('gnu.txt', v), v(3), stat('none', v), ierrno()
  print *, symlnk('gnu.txt', 'gnu3.txt'), link('gnu.txt', 'gnu4.txt'), unlink('gnu3.txt'), unlink('gnu4.txt')
  print *, rename('gnu.txt', 'gnu2.txt'), rename('gnu.txt', 'x')
  open (11, file='gnu2.txt', access='stream', form='formatted')
  s = fgetc(11, c)
  print *, trim(c), s, ftell(11), isatty(11), fstat(11, v), v(8), fnum(11) > 2
  close (11, status='delete')
  print *, getcwd(d), len_trim(d) > 1, hostnm(c), len_trim(c) > 0, umask(18) >= 0
  s = system('exit 3')                               ! not in the print statement, where gfortran waits forever
  print *, s, getpid() > 1, getuid() >= 0, getgid() >= 0, iargc()
end subroutine files_as_functions

subroutine files_with_call()
  implicit none
  integer :: v(13), s
  character(len=30) :: c
  character(len=200) :: d
  open (11, file='gnu.txt', status='replace')
  call fputc(11, 'x', s)
  write (11, '(a)') 'abc'
  close (11)
  call stat('gnu.txt', v, s)
  print *, s, v(8)
  call rename('gnu.txt', 'gnu2.txt', s)
  open (11, file='gnu2.txt', access='stream', form='formatted')
  call fgetc(11, c, s)
  print *, trim(c), s
  call fseek(11, 2, 0)
  call fgetc(11, c)
  call ftell(11, v(1))
  print *, trim(c), v(1)
  close (11)
  call unlink('gnu2.txt', s)
  call unlink('gnu2.txt', v(1))
  call getcwd(d, v(2))
  print *, s, v(1), v(2), len_trim(d) > 1
  call gerror(c)
  print *, c
  call system('exit 2', s)
  call getenv('HOME', d)
  print *, s, trim(d)
  call flush(6)
  call flush
  call sleep(0)
end subroutine files_with_call

subroutine times_as_functions()
  implicit none
  integer(8) :: year = 86400*365
  real :: r(2)
  print *, ctime(year), len(fdate()), time() > 1000000, time8() > 1000000_8, mclock() >= 0, mclock8() >= 0
  print *, etime(r) >= 0, second() >= 0, secnds(0.0) >= 0, dtime(r) >= 0
end subroutine times_as_functions

subroutine times_with_call()
  implicit none
  integer(8) :: year = 86400*365
  integer :: t(9)
  character(len=30) :: c
  real :: r(2), x
  call ctime(year, c)
  print *, c
  call gmtime(86400*365, t)
  print *, t
  call gmtime(951782400, t)
  print *, t
  call gmtime(-1, t)
  print *, t
  call ltime(0, t)
  print *, t
  call idate(t(1:3))
  call itime(t(4:6))
  print *, t(3) > 2000, t(4) < 24
  call etime(r, x)
  print *, x >= 0
  call second(x)
  print *, x >= 0
end subroutine times_with_call

subroutine numbers()
  implicit none
  integer :: v(13), i
  real :: x
  call srand(5)
  i = irand()
  print *, i, irand(), irand(1), irand()
  x = rand(0)
  print *, x >= 0 .and. x < 1
  print *, and(12, 10), or(12, 10), xor(12, 10), lshift(3, 2), rshift(-8, 1), and(.true., .false.)
  print *, complex(1, 2.0), dcmplx(1, 2), dreal((1d0, 2d0)), dimag((1d0, 2d0)), sizeof(v), loc(v) == loc(v(1))
  print *, cotan(1.0), cotand(45.0), cotand(90d0), isnan(x), imagpart((1.0, 2.0))
end subroutine numbers
