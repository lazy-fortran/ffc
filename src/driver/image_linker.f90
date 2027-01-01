!> Joins object files and archives to a program for FortOS. There the code always begins at the same address and the memory too, see
!> design/PROCESSES.md of FortOS. So every address is final and nothing is left to do at the start but to copy the data, which
!> object_start_fortos.a2 does. The program is its code, then the lists of procedures for the start and the end, then the data as they
!> begin. Zeros take no room in it.
!> Object files: System V ABI, chapters 4 and 5, with the supplement for AMD64, table 4.9. Archives: the table of names in ar(5).
module image_linker
  use, intrinsic :: iso_fortran_env, only: int64
  use driver_files, only: text, read_file
  implicit none
  private
  public :: link_image

  integer(int64), parameter :: code_address = int(z'8000c00000', int64), data_address = int(z'8040000000', int64)
  integer, parameter :: header_bytes = 64, first_bytes = 16

  integer, parameter :: p_none = 0, p_code = 1, p_start = 2, p_finish = 3, p_data = 4, p_empty = 5
  type :: section_record
    integer :: part = p_none
    integer(int64) :: first = 0, bytes = 0, alignment = 1    !! first: in the file, from 0
    integer(int64) :: place = 0                      !! in its part, later its address
  end type section_record
  type :: object_record
    character(len=:), allocatable :: content, title
    type(section_record), allocatable :: section(:)
    integer, allocatable :: name_of(:)               !! for each symbol the name that others know, 0: none
    integer(int64) :: symbols = 0, strings = 0       !! where the tables begin
    integer :: local = 0, count = 0
  end type object_record
  type(object_record), allocatable :: object(:)
  integer :: objects

  integer, parameter :: no_object = 0, by_linker = -1, is_shared = -2
  type :: name_record
    integer :: first, last, next
    integer :: object = no_object, section = 0       !! where it is defined
    logical :: is_weak = .false., is_wanted = .false.
    integer(int64) :: value = 0, bytes = 0           !! the address at the end
    integer :: archive = 0                           !! that has it, and where the object file begins there
    integer(int64) :: member = 0
    integer(int64) :: pointer = -1                   !! place of a word with its address in the data
  end type name_record
  type(name_record), allocatable :: name(:)
  integer :: names
  integer, allocatable :: bucket(:)
  character(len=:), allocatable :: letters
  integer :: letters_used

  type :: archive_record
    character(len=:), allocatable :: content, title
    integer(int64), allocatable :: member(:)         !! the object files that are joined already
  end type archive_record
  type(archive_record), allocatable :: archive(:)

  character(len=:), allocatable :: image
  integer(int64) :: length(p_empty), start_of(p_empty), pointers
  character(len=:), allocatable :: trouble

contains

  !> mistake: empty if there is none
  subroutine link_image(files, output_bytes, mistake)
    type(text), intent(in) :: files(:)
    character(len=:), allocatable, intent(out) :: output_bytes, mistake
    integer :: i, first
    trouble = ''
    objects = 0
    names = 0
    letters_used = 0
    letters = repeat(' ', 100000)
    if (allocated(object)) deallocate (object, name, bucket, archive)
    allocate (object(64), name(4096), bucket(0:65535), archive(0))
    bucket = 0
    first = name_number('ffc.start_program')
    name(first)%is_wanted = .true.
    do i = 1, size(files)
      call take_file(files(i)%s)
    end do
    call take_members()
    if (trouble == '') call place_sections()
    if (trouble == '') call define_names()
    if (trouble == '') call write_image(name(first)%value)
    mistake = trouble
    if (mistake == '') call move_alloc(image, output_bytes)
    if (.not. allocated(output_bytes)) output_bytes = ''
  end subroutine link_image

  ! ------ Numbers in a file, lowest byte first. Places from 0

  pure integer(int64) function number_at(c, at, bytes) result(n)
    character(len=*), intent(in) :: c
    integer(int64), intent(in) :: at
    integer, intent(in) :: bytes
    integer :: i
    n = 0
    do i = bytes, 1, -1
      n = ior(ishft(n, 8), int(iachar(c(at + i:at + i)), int64))
    end do
  end function number_at

  pure integer(int64) function signed_at(c, at) result(n)      ! 8 bytes, the highest one can have the sign
    character(len=*), intent(in) :: c
    integer(int64), intent(in) :: at
    n = ior(ishft(number_at(c, at + 4, 4), 32), number_at(c, at, 4))
  end function signed_at

  subroutine put_number(at, n, bytes)                ! into the image
    integer(int64), intent(in) :: at, n
    integer, intent(in) :: bytes
    integer :: i
    do i = 1, bytes
      image(at + i:at + i) = achar(int(ibits(n, 8*(i - 1), 8)))
    end do
  end subroutine put_number

  subroutine complain(what)                          ! the first ones of all
    character(len=*), intent(in) :: what
    if (len(trouble) > 2000) return
    if (trouble /= '') trouble = trouble//new_line('a')
    trouble = trouble//what
  end subroutine complain

  ! ------ Names

  integer function name_number(s) result(n)
    character(len=*), intent(in) :: s
    type(name_record), allocatable :: larger(:)
    character(len=:), allocatable :: more
    integer :: place, i
    place = 0
    do i = 1, len(s)
      place = iand(31*place + iachar(s(i:i)), 16777215)
    end do
    place = iand(place, size(bucket) - 1)
    n = bucket(place)
    do while (n > 0)
      if (name(n)%last - name(n)%first + 1 == len(s)) then
        if (letters(name(n)%first:name(n)%last) == s) return
      end if
      n = name(n)%next
    end do
    if (names == size(name)) then
      allocate (larger(2*names))
      larger(:names) = name
      call move_alloc(larger, name)
    end if
    if (letters_used + len(s) > len(letters)) then
      allocate (character(len=2*(letters_used + len(s))) :: more)
      more(:letters_used) = letters(:letters_used)
      call move_alloc(more, letters)
    end if
    names = names + 1
    n = names
    letters(letters_used + 1:letters_used + len(s)) = s
    name(n) = name_record(letters_used + 1, letters_used + len(s), bucket(place))
    letters_used = letters_used + len(s)
    bucket(place) = n
  end function name_number

  pure function spelling(n) result(s)
    integer, intent(in) :: n
    character(len=name(n)%last - name(n)%first + 1) :: s
    s = letters(name(n)%first:name(n)%last)
  end function spelling

  pure integer(int64) function end_of_text(c, at) result(last)           ! place of the byte 0 behind a text, from 0
    character(len=*), intent(in) :: c
    integer(int64), intent(in) :: at
    last = at
    do while (last < len(c, int64))
      if (c(last + 1:last + 1) == achar(0)) exit
      last = last + 1
    end do
  end function end_of_text

  ! ------ Files

  subroutine take_file(title)
    character(len=*), intent(in) :: title
    character(len=:), allocatable :: content
    logical :: is_there
    call read_file(title, content, is_there)
    if (.not. is_there) then
      call complain(title//': no such file')
    else if (len(content) < header_bytes) then
      call complain(title//': no object file')
    else if (content(:8) == '!<arch>'//new_line('a')) then
      call take_archive(content, title)
    else
      call take_object(content, title)
    end if
  end subroutine take_file

  !> Its first member is the table of names: how many, the places of their members, highest byte first, and the names
  subroutine take_archive(content, title)
    character(len=*), intent(in) :: content, title
    type(archive_record) :: new
    integer(int64) :: at, last, place
    integer :: i, k, n, count
    if (content(9:10) /= '/ ') then
      call complain(title//': an archive without a table of names')
      return
    end if
    new%content = content
    new%title = title
    allocate (new%member(0))
    archive = [archive, new]
    count = int(high_first(content, 68_int64))
    at = 72 + 4_int64*count
    do i = 1, count
      last = end_of_text(content, at)
      if (last >= len(content, int64)) return
      n = name_number(content(at + 1:last))
      if (name(n)%archive == 0) then
        place = 68 + 4_int64*i
        k = size(archive)
        name(n)%archive = k
        name(n)%member = high_first(content, place)
      end if
      at = last + 1
    end do
  end subroutine take_archive

  pure integer(int64) function high_first(c, at) result(n)     ! 4 bytes
    character(len=*), intent(in) :: c
    integer(int64), intent(in) :: at
    integer :: i
    n = 0
    do i = 1, 4
      n = 256*n + iachar(c(at + i:at + i))
    end do
  end function high_first

  subroutine take_members()                          ! of archives, until all names are known that can be
    integer :: n, a
    integer(int64) :: at, bytes
    logical :: is_new
    is_new = .true.
    do while (is_new)
      is_new = .false.
      n = 0
      do while (n < names)
        n = n + 1
        if (.not. name(n)%is_wanted .or. name(n)%object /= no_object .or. name(n)%archive == 0) cycle
        a = name(n)%archive
        at = name(n)%member
        if (any(archive(a)%member == at)) cycle
        archive(a)%member = [archive(a)%member, at]
        if (at + 60 > len(archive(a)%content, int64)) then
          call complain(archive(a)%title//': is cut off')
          return
        end if
        read (archive(a)%content(at + 49:at + 58), *) bytes
        if (at + 60 + bytes > len(archive(a)%content, int64)) then
          call complain(archive(a)%title//': is cut off')
          return
        end if
        call take_object(archive(a)%content(at + 61:at + 60 + bytes), archive(a)%title)
        is_new = .true.
      end do
    end do
  end subroutine take_members

  subroutine take_object(content, title)
    character(len=*), intent(in) :: content, title
    type(object_record), allocatable :: larger(:)
    integer(int64) :: table, entry, flags
    integer :: sections, i, type
    if (objects == size(object)) then
      allocate (larger(2*objects))
      do i = 1, objects
        call move_object(object(i), larger(i))
      end do
      call move_alloc(larger, object)
    end if
    if (len(content) < header_bytes) then
      call complain(title//': no object file')
      return
    end if
    if (content(:6) /= achar(127)//'ELF'//achar(2)//achar(1) .or. number_at(content, 16_int64, 2) /= 1 .or. &
        number_at(content, 18_int64, 2) /= 62) then
      call complain(title//': no object file for x86-64')
      return
    end if
    table = number_at(content, 40_int64, 8)
    sections = int(number_at(content, 60_int64, 2))
    if (table + 64_int64*sections > len(content, int64)) then
      call complain(title//': is cut off')
      return
    end if
    objects = objects + 1
    associate (o => object(objects))
      o%content = content
      o%title = title
      allocate (o%section(0:max(0, sections - 1)))
      do i = 1, sections - 1
        entry = table + 64_int64*i
        type = int(number_at(content, entry + 4, 4))
        flags = number_at(content, entry + 8, 8)
        associate (s => o%section(i))
          s%first = number_at(content, entry + 24, 8)
          s%bytes = number_at(content, entry + 32, 8)
          s%alignment = max(1_int64, number_at(content, entry + 48, 8))
          if (type /= 8 .and. s%first + s%bytes > len(content, int64)) then
            call complain(title//': is cut off')
            return
          end if
          if (type == 2) then
            o%symbols = s%first
            o%count = int(s%bytes/24)
            o%local = int(number_at(content, entry + 44, 4))
            o%strings = number_at(content, table + 64*number_at(content, entry + 40, 4) + 24, 8)
          end if
          if (iand(flags, 2_int64) == 0) cycle      ! not in memory
          if (iand(flags, 1024_int64) /= 0) then
            if (s%bytes > 0) call complain(title//': memory of each thread, which programs for FortOS do not have')
          else if (type == 14) then
            s%part = p_start
          else if (type == 15) then
            s%part = p_finish
          else if (type == 8) then
            s%part = p_empty
          else if (type == 1 .or. type == int(z'70000001')) then
            s%part = merge(p_data, p_code, iand(flags, 1_int64) /= 0)
          end if
        end associate
      end do
    end associate
    call take_names(objects)
  end subroutine take_object

  subroutine move_object(from, to)
    type(object_record), intent(inout) :: from
    type(object_record), intent(out) :: to
    call move_alloc(from%content, to%content)
    call move_alloc(from%title, to%title)
    call move_alloc(from%section, to%section)
    call move_alloc(from%name_of, to%name_of)
    to%symbols = from%symbols
    to%strings = from%strings
    to%local = from%local
    to%count = from%count
  end subroutine move_object

  subroutine take_names(k)
    integer, intent(in) :: k
    integer(int64) :: entry, first, last, value, bytes
    integer :: i, n, section, binding
    associate (o => object(k))
      allocate (o%name_of(0:max(0, o%count - 1)))
      o%name_of = 0
      do i = o%local, o%count - 1
        entry = o%symbols + 24_int64*i
        first = o%strings + number_at(o%content, entry, 4)
        last = end_of_text(o%content, first)
        if (last == first) cycle
        n = name_number(o%content(first + 1:last))
        o%name_of(i) = n
        binding = int(number_at(o%content, entry + 4, 1))/16
        section = int(number_at(o%content, entry + 6, 2))
        value = number_at(o%content, entry + 8, 8)
        bytes = number_at(o%content, entry + 16, 8)
        associate (known => name(n))
          if (section == 0) then
            if (binding /= 2) known%is_wanted = .true.
          else if (section == 65522) then            ! common: the largest one counts
            if (known%object == no_object) known%object = is_shared
            if (known%object /= is_shared) cycle
            known%bytes = max(known%bytes, bytes)
            known%value = max(known%value, value)    ! alignment until it has a place
          else if (known%object == no_object .or. known%object == is_shared .or. known%is_weak .and. binding /= 2) then
            known%object = k
            known%section = section
            known%value = value
            known%is_weak = binding == 2
          else if (binding /= 2) then
            call complain(o%title//': '//spelling(n)//' is also defined in '//object(known%object)%title)
          end if
        end associate
      end do
    end associate
  end subroutine take_names

  ! ------ Places

  pure integer(int64) function aligned(n, alignment)
    integer(int64), intent(in) :: n, alignment
    aligned = (n + alignment - 1)/alignment*alignment
  end function aligned

  subroutine place_sections()
    integer :: k, i, n
    length = 0
    length(p_code) = first_bytes
    do k = 1, objects
      associate (o => object(k))
        do i = 1, ubound(o%section, 1)
          associate (s => o%section(i))
            if (s%part == p_none) cycle
            s%place = aligned(length(s%part), s%alignment)
            length(s%part) = s%place + s%bytes
          end associate
        end do
      end associate
    end do
    do n = 1, names
      if (name(n)%object /= is_shared) cycle
      name(n)%value = aligned(length(p_empty), max(1_int64, name(n)%value))
      length(p_empty) = name(n)%value + name(n)%bytes
    end do
    pointers = aligned(length(p_data), 8_int64)      ! words with addresses, for instructions that load one
    length(p_data) = pointers + 8*count_pointers()
    start_of(p_code) = code_address
    start_of(p_start) = aligned(code_address + length(p_code), 64_int64)
    start_of(p_finish) = start_of(p_start) + length(p_start)
    start_of(p_data) = data_address
    start_of(p_empty) = aligned(data_address + length(p_data), 4096_int64)
    do k = 1, objects
      where (object(k)%section%part /= p_none) object(k)%section%place = object(k)%section%place + start_of(object(k)%section%part)
    end do
  end subroutine place_sections

  integer(int64) function count_pointers() result(count)
    integer(int64) :: first, last, at
    integer :: k, n
    count = 0
    do k = 1, objects
      call next_places(k, first, last, .true.)
      do while (first < last)
        do at = first, last - 24, 24
          if (number_at(object(k)%content, at + 8, 4) /= 9) cycle
          n = object(k)%name_of(number_at(object(k)%content, at + 12, 4))
          if (n == 0) cycle
          if (name(n)%pointer >= 0) cycle
          name(n)%pointer = data_address + pointers + 8*count
          count = count + 1
        end do
        call next_places(k, first, last, .false.)
      end do
    end do
  end function count_pointers

  !> The next table of places that get an address. target: of which section
  subroutine next_places(k, first, last, is_first, target)
    integer, intent(in) :: k
    integer(int64), intent(inout) :: first, last
    logical, intent(in) :: is_first
    integer, intent(out), optional :: target
    integer, save :: i
    integer(int64) :: table, entry
    integer :: goal
    if (is_first) i = 0
    table = number_at(object(k)%content, 40_int64, 8)
    do while (i < ubound(object(k)%section, 1))
      i = i + 1
      entry = table + 64_int64*i
      if (number_at(object(k)%content, entry + 4, 4) /= 4) cycle
      goal = int(number_at(object(k)%content, entry + 44, 4))
      if (goal > ubound(object(k)%section, 1)) cycle
      if (object(k)%section(goal)%part == p_none .or. object(k)%section(i)%bytes == 0) cycle
      if (present(target)) target = goal
      first = object(k)%section(i)%first
      last = first + object(k)%section(i)%bytes
      return
    end do
    first = 0
    last = 0
  end subroutine next_places

  subroutine define_names()                          ! each gets its address
    integer :: n
    integer(int64) :: in_image
    in_image = aligned(start_of(p_finish) + length(p_finish), 64_int64)
    call give('image.start_list', start_of(p_start))
    call give('image.finish_list', start_of(p_finish))
    call give('image.lists_end', start_of(p_finish) + length(p_finish))
    call give('image.data', in_image)
    call give('image.data_place', data_address)
    call give('image.data_end', data_address + aligned(length(p_data), 8_int64))
    call give('image.memory_end', start_of(p_empty) + length(p_empty))
    do n = 1, names
      associate (known => name(n))
        if (known%object > 0) then
          known%value = known%value + object(known%object)%section(known%section)%place
        else if (known%object == is_shared) then
          known%value = known%value + start_of(p_empty)
        else if (known%object == no_object .and. known%is_wanted) then
          call complain('undefined: '//spelling(n))
        end if
      end associate
    end do
  end subroutine define_names

  subroutine give(s, value)
    character(len=*), intent(in) :: s
    integer(int64), intent(in) :: value
    integer :: n
    n = name_number(s)
    name(n)%object = by_linker
    name(n)%value = value
  end subroutine give

  ! ------ The program

  subroutine write_image(first)                      ! address of the first instruction
    integer(int64), value :: first
    integer(int64) :: data_start, at
    integer :: k, i, n
    data_start = aligned(start_of(p_finish) + length(p_finish), 64_int64) - code_address
    image = repeat(achar(0), int(data_start + aligned(length(p_data), 8_int64)))
    image(1:1) = achar(233)                          ! jmp
    call put_number(1_int64, first - code_address - 5, 4)
    do k = 1, objects
      associate (o => object(k))
        do i = 1, ubound(o%section, 1)
          associate (s => o%section(i))
            if (s%part == p_none .or. s%part == p_empty) cycle
            at = place_in_image(s%part, s%place)
            image(at + 1:at + s%bytes) = o%content(s%first + 1:s%first + s%bytes)
          end associate
        end do
      end associate
    end do
    do n = 1, names
      if (name(n)%pointer >= 0) call put_number(place_in_image(p_data, name(n)%pointer), name(n)%value, 8)
    end do
    do k = 1, objects
      call settle_places(k)
      if (len(trouble) > 2000) return
    end do
  end subroutine write_image

  pure integer(int64) function place_in_image(part, address) result(at)
    integer, intent(in) :: part
    integer(int64), intent(in) :: address
    at = address - code_address
    if (part == p_data) at = address - data_address + aligned(start_of(p_finish) + length(p_finish), 64_int64) - code_address
  end function place_in_image

  subroutine settle_places(k)
    integer, intent(in) :: k
    integer(int64) :: first, last, at, place, address, more, goal, entry
    integer :: target, type, symbol, n, section
    call next_places(k, first, last, .true., target)
    associate (o => object(k))
      do while (first < last)
        do at = first, last - 24, 24
          address = o%section(target)%place + number_at(o%content, at, 8)
          place = place_in_image(o%section(target)%part, address)
          type = int(number_at(o%content, at + 8, 4))
          symbol = int(number_at(o%content, at + 12, 4))
          more = signed_at(o%content, at + 16)
          n = o%name_of(symbol)
          if (n > 0) then
            goal = name(n)%value
          else
            entry = o%symbols + 24_int64*symbol
            section = int(number_at(o%content, entry + 6, 2))
            goal = number_at(o%content, entry + 8, 8)
            if (section > 0 .and. section <= ubound(o%section, 1)) goal = goal + o%section(section)%place
          end if
          select case (type)
          case (1)                                   ! an address
            call put_number(place, goal + more, 8)
          case (2, 4)                                ! a distance. 4: of a call
            call put_distance(goal + more - address)
          case (9)                                   ! the distance to a word with the address
            call put_distance(name(n)%pointer + more - address)
          case (41, 42)                              ! the same. mov r, [rip + n] becomes lea r, [rip + n]
            if (image(place - 1:place - 1) /= achar(139)) then
              call complain(o%title//': an unknown instruction with the address of a name')
              return
            end if
            if (goal == 0) then                      ! a name that nobody has: mov r, 0
              call put_zero(place)
            else
              image(place - 1:place - 1) = achar(141)
              call put_distance(goal + more - address)
            end if
          case default
            call complain(o%title//': an unknown kind of place')
            return
          end select
        end do
        call next_places(k, first, last, .false., target)
      end do
    end associate

  contains

    subroutine put_distance(n)
      integer(int64), intent(in) :: n
      if (abs(n) > 2147483647_int64) call complain(object(k)%title//': '//wanted()// &
        ' is too far away for a distance of 32 bits')
      call put_number(place, n, 4)
    end subroutine put_distance

    function wanted() result(s)
      character(len=:), allocatable :: s
      s = 'a part'
      if (n > 0) s = spelling(n)
    end function wanted

    subroutine put_zero(place)                       ! REX mov r/m, 0 in the place of REX 8b r, [rip + n]
      integer(int64), intent(in) :: place
      integer :: rex, register
      rex = iachar(image(place - 2:place - 2))
      register = iand(ishft(iachar(image(place:place)), -3), 7)
      image(place - 2:place - 2) = achar(72 + merge(1, 0, iand(rex, 4) /= 0))
      image(place - 1:place - 1) = achar(199)
      image(place:place) = achar(192 + register)
      call put_number(place, 0_int64, 4)
    end subroutine put_zero
  end subroutine settle_places

end module image_linker
