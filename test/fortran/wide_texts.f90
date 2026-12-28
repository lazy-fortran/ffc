! Texts of kind 4: lengths, parts, intrinsic procedures, conversions, transfers and files in UTF-8.
module wide_tools
  implicit none
  integer, parameter :: u = selected_char_kind('ISO_10646')
contains
  subroutine show(name, text)
    character(len=*), intent(in) :: name
    character(kind=u, len=*), intent(in) :: text
    integer :: i
    print '(a, i4, 20(1x, z0))', name, len(text), (ichar(text(i:i)), i=1, len(text))
  end subroutine show

  function framed(text) result(r)
    character(kind=u, len=*), intent(in) :: text
    character(kind=u, len=len(text) + 2) :: r
    r = u_'<'//text//u_'>'
  end function framed
end module wide_tools

program wide_texts
  use wide_tools
  implicit none
  character(kind=u, len=5) :: a, list(3)
  character(kind=u, len=:), allocatable :: b
  character(kind=u, len=1) :: letter
  character(len=5) :: usual
  character(kind=u, len=4) :: wide_line(2)
  character(len=20) :: name
  class(*), allocatable :: any_value
  integer :: i, number, place
  a = char(int(z'20AC'), u)//u_'b'//char(int(z'1F600'), u)
  call show('padded', a)
  call show('part', a(2:4))
  call show('trim', trim(a))
  call show('adjustl', adjustl(u_'  '//trim(a)))
  call show('adjustr', adjustr(a))
  call show('repeat', repeat(a(1:2), 2))
  call show('function', framed(trim(a)))
  print *, len(a), len_trim(a), index(a, a(3:3)), scan(a, u_'xb'), verify(a, a(1:2)), index(u_'abab', u_'ab', .true.)
  print *, a > u_'z', a == a(1:3), u_'ab' < u_'b', u_'a' <= u_'b', iachar(a(3:3)), kind(a)
  b = a(1:3)//u_'x'
  call show('allocated', b)
  b = 'usual'
  call show('from kind 1', b)
  a = 'xyz'
  call show('assigned', a)
  a(2:2) = char(int(z'3B1'), u)
  usual = a
  print '(2a)', 'to kind 1 ', usual
  list = [character(kind=u, len=5) :: u_'pear', u_'apple', u_'plum']
  print '(a, 3(1x, a))', 'list', list
  print '(a, 2(1x, a))', 'extremes', maxval(list), minval(list)
  print *, maxloc(list), minloc(list), findloc(list, u_'plum')
  print '(a, 3(1x, a))', 'eoshift', eoshift(list, 1)
  letter = a(2:2)
  select case (letter)
  case (u_'a':u_'z')
    print *, 'a small letter'
  case (char(int(z'3B0'), u):char(int(z'3B9'), u))
    print *, 'Greek'
  case default
    print *, 'another one'
  end select
  allocate (any_value, source=u_'abc')
  select type (any_value)
  type is (character(kind=1, len=*))
    print *, 'kind 1'
  type is (character(kind=u, len=*))
    call show('dynamic', any_value)
  end select
  write (wide_line, '(i4, /, a3)') 42, 'end'
  call show('internal 1', wide_line(1))
  call show('internal 2', wide_line(2))
  read (wide_line(1), *) number
  print *, number
  open (newunit=place, file='wide_texts.tmp', encoding='utf-8')
  a = char(int(z'E9'), u)//u_'t'//char(int(z'E9'), u)//char(int(z'20AC'), u)
  write (place, '(a, i2)') a(1:4), 7
  write (place, *) '"', a(1:4), '"'
  inquire (place, encoding=name)
  print *, trim(name)
  rewind (place)
  read (place, '(1x, a3, i2)') b, number
  call show('from UTF-8', b)
  print *, number
  read (place, *) a
  call show('list', a)
  rewind (place)
  read (place, '(a)') usual
  print *, ichar(usual(1:1)), usual(4:4)
  close (place)
  open (newunit=place, file='wide_texts.tmp', access='stream', form='unformatted')
  inquire (place, size=i)
  print *, 'bytes', i
  close (place, status='delete')
end program wide_texts
