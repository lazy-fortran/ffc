! Numbers and messages of errors, answers of inquire and rare forms of fields, as gfortran has them
program errors_of_transfers
  call units()
  call names()
  call fields()
contains
  subroutine units()
  character(120) :: m
  character(20) :: a, cr*300
  integer :: i, r, k
  real :: x
  complex :: z
  logical :: l
  integer(8) :: r8
  character(20) :: t
  integer :: n1=-1, n7=-7
  m=' '
  write(n1,*,iostat=i,iomsg=m) 1
  print *, 1, i, trim(m)
  m=' '
  read(n7,*,iostat=i,iomsg=m) k
  print *, 2, i, trim(m)
  m=' '
  open(n7,iostat=i,iomsg=m)
  print *, 3, i, trim(m)
  m=' '
  rewind(n7,iostat=i,iomsg=m)
  print *, 5, i, trim(m)
  m=' '
  backspace(n7,iostat=i,iomsg=m)
  print *, 6, i, trim(m)
  m=' '
  endfile(n7,iostat=i,iomsg=m)
  print *, 7, i, trim(m)
  m=' '
  flush(n7,iostat=i,iomsg=m)
  print *, 8, i, trim(m)
  m=' '
  inquire(n7,iostat=i,iomsg=m, exist=l)
  print *, 9, i, trim(m), l
  m=' '
  k=-1
  inquire(k,iostat=i,iomsg=m, exist=l)
  print *, 10, i, trim(m), l
  r8 = 2_8*huge(0)+30
  m=' '
  inquire(r8,iostat=i,iomsg=m, exist=l)
  print *, 11, i, trim(m), l
  m=' '
  open(r8,iostat=i,iomsg=m)
  print *, 12, i, trim(m)
  m=' '
  close(r8,iostat=i,iomsg=m)
  print *, 13, i, trim(m)
  m=' '
  rewind(r8,iostat=i,iomsg=m)
  print *, 14, i, trim(m)
  m=' '
  write(-r8,*,iostat=i,iomsg=m) 1
  print *, 15, i, trim(m)
  m=' '
  write(a,'(E15.0)',iostat=i,iomsg=m) 1e5
  print *, 16, i, trim(m)
  m=' '
  write(a,'(ES15.0)',iostat=i,iomsg=m) 1e5
  print *, 21, i, trim(m), a
  m=' '
  write(a,'(3PE15.0)',iostat=i,iomsg=m) 1e5
  print *, 22, i, trim(m), a
  m=' '
  write(a,'(-1PE15.1)',iostat=i,iomsg=m) 1e5
  print *, 23, i, trim(m), a
  open(10,status='scratch',form='unformatted',recl=8)
  m=' '
  write(10,iostat=i,iomsg=m) 1,2,3
  print *, 24, i, trim(m)
  close(10)
  open(10,status='scratch')
  write(10,'(a)') '1 2 3.4 q'
  rewind(10)
  m=' '
  read(10,*,iostat=i,iomsg=m) k,k,l
  print *, 25, i, trim(m)
  rewind(10)
  m=' '
  read(10,*,iostat=i,iomsg=m) k,k,l,x
  print *, 26, i, trim(m)
  rewind(10)
  m=' '
  read(10,*,iostat=i,iomsg=m) k,k,x,l
  print *, 27, i, trim(m)
  rewind(10)
  m=' '
  read(10,*,iostat=i,iomsg=m) z
  print *, 28, i, trim(m)
  rewind(10)
  m=' '
  read(10,trim('(i0)'),iostat=i,iomsg=m) k
  print *, 29, i, trim(m)
  rewind(10)
  m=' '
  read(10,trim('(f0.2)'),iostat=i,iomsg=m) x
  print *, 30, i, trim(m)
  rewind(10)
  t='(l0)'
  m=' '
  read(10,t,iostat=i,iomsg=m) l
  print *, 31, i, trim(m)
  rewind(10)
  t='(f0.2)'
  m=' '
  read(10,t,iostat=i,iomsg=m) x
  print *, 31, i, trim(m)
  rewind(10)
  t='(a0)'
  m=' '
  read(10,t,iostat=i,iomsg=m) a
  print *, 32, i, trim(m)
  close(10)
  open(10,status='scratch')
  endfile 10
  m=' '
  endfile(10,iostat=i,iomsg=m)
  print *, 34, i, trim(m)
  m=' '
  write(10,*,iostat=i,iomsg=m) 5
  print *, 35, i, trim(m)
  close(10)
  do k=1,8
  a='1.5x'
  if (k==2) a='.x'
  if (k==3) a='t'
  if (k==4) a='1x'
  if (k==5) a='2.'
  if (k==6) a='3 4*'
  if (k==7) a='3*x'
  if (k==8) a='0*1'
  m=' '
  read(a,*,iostat=i,iomsg=m) l
  print *, 40+k, 'l', i, trim(m)
  m=' '
  read(a,*,iostat=i,iomsg=m) r
  print *, 40+k, 'i', i, trim(m)
  m=' '
  read(a,*,iostat=i,iomsg=m) x
  print *, 40+k, 'x', i, trim(m)
  m=' '
  read(a,*,iostat=i,iomsg=m) z
  print *, 40+k, 'z', i, trim(m)
  m=' '
  read(a,*,iostat=i,iomsg=m) t
  print *, 40+k, 't', i, trim(m), t
  end do
  open(10,status='scratch')
  inquire(10,recl=r8,position=t)
  print *, r8, t
  write(10,*) 1
  inquire(10,position=t)
  print *, t
  backspace 10
  inquire(10,position=t)
  print *, t
  write(10,*) 1
  write(10,*) 1
  backspace 10
  inquire(10,position=t)
  print *, t
  read(10,*)
  inquire(10,position=t)
  print *, t
  close(10)
  open(10,status='scratch',position='append')
  inquire(10,position=t)
  print *, t
  rewind 10
  inquire(10,position=t)
  print *, t
  read(10,*,iostat=i)
  inquire(10,position=t)
  print *, t
  r=1
  open(newunit=r,file='/nonex/x',iostat=i)
  print *, r
  m=' '
  open(11,file='/dev/null')
  write(11,*) 5
  rewind 11
  read(11,*,iostat=i,iomsg=m) k
  print *, 60, i,trim(m)
  m=' '
  open(12,access='append',position='asis',iostat=i,iomsg=m)
  print *, 61, i,trim(m)
  close (10)
  end subroutine
  subroutine names()
 type mt
  character(2) :: ch(2) = ['aa','bb']
 end type
 type(mt) :: x(2)
 character(2) :: s = 'ab'
 integer :: v(3), i, k
 character(80) :: m, t(20)
 namelist /n/ x, s, v
 t(1:16) = [character(80) :: '&n x(1)%ch(1)(2) = "z" /', &
   '&n x(1)%ch(1)(:3)="z" /', '&n x(1)%ch(1)(k:)="z" /', '&n s(0:1)="z" /', &
   '&n v(4)=1 /', '&n v(0:2)=1 /', '&n v(k)=1 /', &
   '&n v(1,2)=1 /', '&n v=1,2,3,4 /', '&n v(1:3:0)=1 /', '&n q=1 /', '&n v 1 /', '&n s=1 /', &
   '&n v(1)(2)=1 /', '&n x%ch="a","b" /', '&n v(1:2)=1,2,3 /']
 do i = 1, 16
  m = ' '
  read(t(i), n, iostat=k, iomsg=m)
  print *, i, k, trim(m)
 end do
  end subroutine
  subroutine fields()
  character(7) :: a
  character(10) :: b(2, 3)
  character(30) :: c
  character(20) :: file
  integer :: i, k, v(3)
  real :: x, y
  logical :: is_there
  complex :: z
  a = '111111'
  read (a(1:6), '(bz, b8)') k
  print *, k
  read (a(1:6), '(bz, i8)') k
  print *, k
  c = '(nan(0x11),2)'
  read (c, *) z
  print *, z
  c = '3;3,'
  read (c, *, decimal='comma') x, y
  print *, x, y
  c = '3.5'
  read (c, *, decimal='comma', iostat=i) x
  print *, i
  b = '----------'
  write (b(2:1:-1, 1:3:2), '(i3)') 1, 2, 3, 4
  print '(2a11)', b
  open (10, status='scratch')
  write (10, '(a, t1, a)', advance='no') 'xxxxxxxxx', 'abc'
  write (10, '(a)') 'def'
  write (10, trim('(i2, $)')) 1, 2, 3
  write (10, '(i2)') 4
  rewind (10)
  read (10, '(a)') c
  print *, c
  read (10, '(a)') c
  print *, c
  close (10)
  open (10, status='scratch')
  write (10, '(a4, tl2)', advance='no') 'abcd'
  write (10, '(a2)') 'xy'
  rewind (10)
  read (10, '(a)') c
  print *, c
  close (10)
  open (10, file='names.txt')
  inquire (file='./names.txt', number=i)
  print *, i
  close (10, status='delete')
  file = 'names.txt'//achar(0)//'more'
  open (10, file=file)
  inquire (file='names.txt', exist=is_there)
  print *, is_there
  close (10, status='delete')
  end subroutine
  end program
