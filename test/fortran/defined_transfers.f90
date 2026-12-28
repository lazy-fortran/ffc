!$fo language(gnu)
! Defined input and output, formatted, list-directed and unformatted
module all_forms_m
  type t
    integer :: a = 1
    real :: b = 2.5
  contains
    procedure :: w
    procedure :: r
    procedure :: wu
    procedure :: ru
    generic :: write (formatted) => w
    generic :: read (formatted) => r
    generic :: write (unformatted) => wu
    generic :: read (unformatted) => ru
  end type
  type, extends(t) :: e
    integer :: c = 7
  end type
contains
  subroutine w(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    character(20) :: f
    if (iotype == 'LISTDIRECTED') then
      write (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else if (size(v_list) == 2) then
      write (f, '("(i",i0,",f",i0,".2)")') v_list
      write (unit, f, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else
      write (unit, '(a,"|",i0,"|",f0.1)', iostat=iostat, iomsg=iomsg) iotype, dtv%a, dtv%b
    end if
  end subroutine
  subroutine r(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
  end subroutine
  subroutine wu(dtv, unit, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    write (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
  subroutine ru(dtv, unit, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
end module

subroutine all_forms()
  use all_forms_m
  type(t) :: x, y(3)
  class(t), allocatable :: c
  type(e) :: z
  character(80) :: s
  print *, x
  print *, 5, x, 6
  print *, 'a', x, 'b'
  print '(dt)', x
  print '(i3,dt"ab""c",i3)', 5, x, 6
  print '(dt(5,8),"!",i3)', x, 6
  print '(2(dt"q",1x))', y
  write (s, *) x
  print *, trim(s), '|'
  write (s, '(dt"k(",i2)') x, 9
  print *, s
  print *, y
  allocate (e :: c)
  c%a = 44
  print *, c
  print '(dt"class")', c
  s = '11 12.5 33'
  read (s, *) x, i
  print *, x, i
  open (10, status='scratch', form='unformatted')
  x%a = 77
  write (10) 1, x, 2
  rewind (10)
  read (10) i, y(2), j
  print *, i, y(2), j
  close (10)
end subroutine all_forms

module several_objects_m
  type t
    integer :: a = 1
    real :: b = 2.5
  contains
    procedure :: w
    procedure :: r
    procedure :: wu
    procedure :: ru
    generic :: write (formatted) => w
    generic :: read (formatted) => r
    generic :: write (unformatted) => wu
    generic :: read (unformatted) => ru
  end type
  type, extends(t) :: e
    integer :: c = 7
  end type
contains
  subroutine w(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    character(20) :: f
    if (iotype == 'LISTDIRECTED') then
      write (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else if (size(v_list) == 2) then
      write (f, '("(i",i0,",f",i0,".2)")') v_list
      write (unit, f, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else
      write (unit, '(a,"|",i0,"|",f0.1)', iostat=iostat, iomsg=iomsg) iotype, dtv%a, dtv%b
    end if
  end subroutine
  subroutine r(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
  end subroutine
  subroutine wu(dtv, unit, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    write (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
  subroutine ru(dtv, unit, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
end module

subroutine several_objects()
  use several_objects_m
  type(t) :: x, y(3)
  character(80) :: s
  open (10, status='scratch')
  write (10, '(a)') '1 1.5', '2 2.5', '3 3.5', '4 4.5', '5 5.5'
  rewind (10)
  read (10, *) x, y
  print *, x%a, y%a
  close (10)
end subroutine several_objects

module without_advancing_m
  type t
    integer :: a = 1
    real :: b = 2.5
  contains
    procedure :: w
    procedure :: r
    procedure :: wu
    procedure :: ru
    generic :: write (formatted) => w
    generic :: read (formatted) => r
    generic :: write (unformatted) => wu
    generic :: read (unformatted) => ru
  end type
  type, extends(t) :: e
    integer :: c = 7
  end type
contains
  subroutine w(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    character(20) :: f
    if (iotype == 'LISTDIRECTED') then
      write (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else if (size(v_list) == 2) then
      write (f, '("(i",i0,",f",i0,".2)")') v_list
      write (unit, f, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
    else
      write (unit, '(a,"|",i0,"|",f0.1)', iostat=iostat, iomsg=iomsg) iotype, dtv%a, dtv%b
    end if
  end subroutine
  subroutine r(dtv, unit, iotype, v_list, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    character(*), intent(in) :: iotype
    integer, intent(in) :: v_list(:)
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, *, iostat=iostat, iomsg=iomsg) dtv%a, dtv%b
  end subroutine
  subroutine wu(dtv, unit, iostat, iomsg)
    class(t), intent(in) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    write (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
  subroutine ru(dtv, unit, iostat, iomsg)
    class(t), intent(inout) :: dtv
    integer, intent(in) :: unit
    integer, intent(out) :: iostat
    character(*), intent(inout) :: iomsg
    read (unit, iostat=iostat, iomsg=iomsg) dtv%b, dtv%a
  end subroutine
end module

subroutine without_advancing()
  use without_advancing_m
  type(t) :: x, y(3)
  character(80) :: s
  open (10, status='scratch')
  write (10, '(a)') '1 1.5', '2 2.5', '3 3.5', '4 4.5', '5 5.5'
  rewind (10)
  read (10, *) i
  read (10, '(dt)', advance='no') x
  print *, x%a, i
  read (10, *) i
  print *, i
  close (10)
end subroutine without_advancing

program test
  call all_forms()
  call several_objects()
  call without_advancing()
end program test
