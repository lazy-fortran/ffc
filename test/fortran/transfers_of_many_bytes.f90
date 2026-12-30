! Large unformatted transfers go past the buffer: they have to meet what stands in it, and gaps between the elements
program transfers_of_many_bytes
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer, parameter :: n = 30000
  integer(int64) :: a(n), b(n), c(3), i
  integer :: u, q, status
  character(3) :: text
  character(9) :: answer
  a = [(i*7, i=1, n)]
  do q = 1, 2
    if (q == 1) open (newunit=u, status='scratch', access='stream', form='unformatted', asynchronous='yes')
    if (q == 2) open (newunit=u, status='scratch', form='unformatted')
    write (u) 1_int64, 2_int64
    write (u) a, 5_int64
    write (u) a(1:n:3)
    write (u) 9_int64
    inquire (u, asynchronous=answer)
    rewind (u)
    b = 0
    if (q == 1) read (u) c(1:2), b, c(3)
    if (q == 2) read (u) c(1:2)
    if (q == 2) read (u) b, c(3)
    print *, answer, c, all(a == b)
    read (u) b(1:n:3)
    print *, all(b(1:n:3) == a(1:n:3)), b(4)
    read (u) c(1)
    read (u, iostat=status) c(2)
    print *, c(1), status
    if (q == 2) exit
    read (u, iostat=status, pos=9) c(2), b(n:1:-1)
    print *, c(2), b(n), b(1), status
    write (u, pos=80001) a(1:20000)
    read (u, pos=80001) b(1:20001)
    print *, all(b(1:20000) == a(1:20000)), b(20001)
    read (u, pos=8*(n + n/3) - 80, iostat=status) b
    print *, status
    close (u)
  end do
  close (u)

  ! A short record gives the first elements their values
  open (newunit=u, status='scratch', form='unformatted')
  write (u) 1_int64, 2_int64
  rewind (u)
  c = 7
  read (u, iostat=status) c
  print *, c, status
  close (u)

  ! Behind the last record: only a value or the next record meets the end of the file
  open (newunit=u, status='scratch')
  write (u, '(a)') 'one'
  rewind (u)
  read (u, '()')
  read (u, '(3x)', advance='no', iostat=status)
  print *, status
  read (u, '(3x,a)', advance='no', iostat=status) text
  print *, status
  rewind (u)
  read (u, '()')
  read (u, '(3x)', iostat=status)
  print *, status
  close (u)
end program transfers_of_many_bytes
