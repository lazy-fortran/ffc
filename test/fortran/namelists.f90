!$fo language(gnu)
! Namelist groups: the form of the output, and input with subscripts, ranges, repeated and missing values, comments
subroutine write_types()
  implicit none
  type p
    integer :: i = 3
    real :: x(2) = [1.5, 2.5]
  end type
  type q
    type(p) :: one
    type(p) :: many(2)
    character(3) :: c = 'abc'
  end type
  integer :: l1
  integer :: n = 5, l(3) = [1, 1, 2], m(2, 2) = 7
  real(8) :: d = 1.25d0
  complex :: z = (1.0, 2.0)
  logical :: b = .true.
  character(5) :: t = "it's"
  character(2) :: ts(2) = ['ab', 'ab']
  integer(1) :: k = 4
  integer :: long(30) = [(l1, l1=1, 30)]

  type(q) :: w
  type(p) :: v(2)
  namelist /Group/ n, l, m, d, z, b, t, ts, k, w, v, long
  write (*, nml=group)
  write (*, group, delim='quote')
  open (10, delim='apostrophe', status='scratch')
  write (10, group)
  rewind 10
  n = 0; w%many(2)%x = 0; long = 0
  read (10, group)
  print *, n, w%many(2)%x, long
end subroutine write_types
subroutine write_lines()
  implicit none
  integer :: l(5) = [1,2,3,4,5], z(0), m(11) = [1,2,3,4,5,6,7,8,9,10,11], one = 1
  character(30) :: buf(8) = " "; character(20) :: t = 'x'
  character(200) :: c = 'y'
  integer(8) :: k = 7
  integer(2) :: h = 7
  logical(1) :: q = .false.
  complex(8) :: zz = (1d0, -2d0)
  type p
    integer :: i = 1
  end type
  type, extends(p) :: r
    integer :: j = 2
  end type
  type(r) :: e
  integer, allocatable :: a(:)
  integer :: i
  namelist /g/ l, one, m, k, h, q, zz, e
  namelist /s/ one, t
  namelist /u/ a, one
  allocate(a(2)); a = 3
  write (*, g)
  write (buf, s)
  do i = 1, 8
    print *, '[', buf(i), ']'
  end do
  write (*, s, delim='none')
  write (*, u)
  print s
  write (*, s, decimal='comma')
end subroutine write_lines
subroutine read_groups()
  implicit none
  type p
    integer :: i = 0
    real :: x(2) = 0
  end type
  integer :: n = 0, l(6) = 0, m(2,3) = 0, ios
  real :: x = 0
  logical :: b = .false., tt = .false.
  character(6) :: s = 'abcdef', sa(2) = 'zz'
  complex :: z = 0
  type(p) :: w, v(3)
  character(100) :: msg
  namelist /g/ n, l, m, x, b, tt, s, sa, z, w, v
  open (10, status='scratch')
  write (10, '(a)') 'junk line', '&other n=99 /', ' &G n = 5, ! comment', ' l(2:4) = 3*7', ' l(6)=1,', &
    'm(:,2) = 4, 5 X=2.5e0 b=t tt=.true. s(2:3)="XY"', 'sa = ''it''''s'', "two"', 'z=(1.0, 2.0)', &
    'w%i=3 w%x = 1.0,2.0', 'v(2)%i = 8, v(2)%x(2)=9', 'v(3) = 1, 2.0, 3.0 /', '&g n=6, l = 1,,3 &end', '&g', 'l=2*,5', &
    'x = 3', '/', '&g nope = 3 /', '$g n=12 $end', '&g l(3)=1,2,3 v%i = 1,2,3 /'
  rewind 10
  read (10, g); print *, n, l, m, x, b, tt, s, sa, z, w%i, w%x, v
  read (10, g); print *, n, l
  read (10, g); print *, n, l, x
  read (10, g, iostat=ios, iomsg=msg); print *, ios, trim(msg)
  read (10, g, iostat=ios); print *, ios, n
  read (10, g, iostat=ios); print *, ios, l, v%i
  read (10, g, iostat=ios); print *, ios
end subroutine read_groups
program namelists
  call write_types()
  call write_lines()
  call read_groups()
end program namelists
